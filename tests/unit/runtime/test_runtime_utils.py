# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch
from torch._utils import _flatten_dense_tensors
import deepspeed.comm as dist
import pytest
from typing import Dict

import deepspeed
import deepspeed.runtime.utils as ds_utils
import deepspeed.utils.groups as groups
from deepspeed.accelerator import get_accelerator
from deepspeed.moe.layer import MoE
from deepspeed.moe.utils import is_moe_param, split_params_into_different_moe_groups_for_optimizer
from deepspeed.runtime.bf16_optimizer import BF16_Optimizer

from unit.common import DistributedTest


def test_call_to_str():
    c2s = ds_utils.call_to_str

    assert c2s('int') == 'int()'
    assert c2s('int', 3) == 'int(3)'
    assert c2s('int', 3, 'jeff') == 'int(3, \'jeff\')'

    assert c2s('hello', val=3) == 'hello(val=3)'
    assert c2s('hello', 1138, val=3) == 'hello(1138, val=3)'


def test_move_to_device_respects_criterion_func():

    class _TrackedTensor(torch.Tensor):

        @staticmethod
        def __new__(cls, data):
            obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
            obj.to_called = False
            return obj

        def to(self, *args, **kwargs):
            self.to_called = True
            out = super().to(*args, **kwargs)
            if not isinstance(out, _TrackedTensor):
                out = _TrackedTensor(out)
            return out

    excluded = _TrackedTensor(torch.tensor([1.0, 2.0]))
    included = _TrackedTensor(torch.tensor([3.0, 4.0]))

    # Use a tensor predicate that would fail if called on the outer list itself.
    result = ds_utils.move_to_device([excluded, included],
                                     "cpu",
                                     criterion_func=lambda t: t.numel() == 2 and t is included)

    assert result[0] is excluded
    assert not excluded.to_called
    assert result[1] is included
    assert included.to_called


def test_move_to_device_preserves_non_tensors_and_namedtuples():
    from collections import namedtuple

    Pair = namedtuple("Pair", ["left", "right"])
    pair = Pair(torch.tensor([1.0]), None)

    assert ds_utils.move_to_device(None, "cpu") is None
    assert ds_utils.move_to_device(42, "cpu") == 42
    assert ds_utils.move_to_device("label", "cpu") == "label"

    moved_pair = ds_utils.move_to_device(pair, "cpu")
    assert isinstance(moved_pair, Pair)
    assert torch.equal(moved_pair.left, pair.left)
    assert moved_pair.right is None

    nested = {"t": torch.tensor([2.0]), "meta": ("tag", None, 7)}
    moved_nested = ds_utils.move_to_device(nested, "cpu")
    assert torch.equal(moved_nested["t"], nested["t"])
    assert moved_nested["meta"] == ("tag", None, 7)


def test_move_to_device_out_of_place_when_criterion_is_none():

    class _NewStorageTrackedTensor(torch.Tensor):

        @staticmethod
        def __new__(cls, data):
            obj = torch.Tensor._make_subclass(cls, data.clone(), require_grad=False)
            obj.to_called = False
            return obj

        def to(self, *args, **kwargs):
            self.to_called = True
            # Always return a distinct instance with fresh storage to exercise cross-device behavior on CPU.
            out = super().to(*args, **kwargs)
            return _NewStorageTrackedTensor(out)

    # 1. When criterion_func is provided and matches, backing storage is updated in-place.
    excluded = _NewStorageTrackedTensor(torch.tensor([1.0, 2.0]))
    included = _NewStorageTrackedTensor(torch.tensor([3.0, 4.0]))
    orig_excluded_ptr = excluded.data_ptr()

    moved_filtered = ds_utils.move_to_device([excluded, included],
                                             "cpu",
                                             criterion_func=lambda t: t is included)
    assert moved_filtered[0] is excluded
    assert moved_filtered[0].data_ptr() == orig_excluded_ptr
    assert not excluded.to_called
    assert moved_filtered[1] is included
    assert included.to_called

    # 2. When criterion_func is None, tensors are moved strictly out-of-place.
    t = _NewStorageTrackedTensor(torch.tensor([5.0, 6.0]))
    orig_ptr = t.data_ptr()
    moved = ds_utils.move_to_device(t, "cpu")
    assert moved is not t
    assert moved.data_ptr() != orig_ptr
    assert moved.data_ptr() != t.data_ptr()
    assert t.to_called

    # 3. Real torch.Tensor with criterion_func=None does not mutate the original tensor or break autograd.
    real_t = torch.tensor([1.0, 2.0], device="cpu")
    moved_meta = ds_utils.move_to_device(real_t, "meta")
    assert moved_meta.device.type == "meta"
    assert real_t.device.type == "cpu"

    x = torch.tensor([1.0, 2.0], requires_grad=True)
    y = x * 3.0
    moved_y = ds_utils.move_to_device(y, "cpu")
    assert moved_y.requires_grad
    assert moved_y.grad_fn is y.grad_fn
    moved_y.sum().backward()
    assert torch.equal(x.grad, torch.tensor([3.0, 3.0]))


def test_move_to_device_preserves_mappings_and_custom_to_objects():
    from collections import Counter, OrderedDict, UserDict, defaultdict
    from collections.abc import Mapping
    from types import MappingProxyType, SimpleNamespace

    class _ExtraAttrUserDict(UserDict):

        def __init__(self, data=None, tag="default"):
            super().__init__(data)
            self.tag = tag

    class _ReadOnlyMapping(Mapping):

        def __init__(self, data):
            self._data = dict(data)

        def __getitem__(self, key):
            return self._data[key]

        def __iter__(self):
            return iter(self._data)

        def __len__(self):
            return len(self._data)

    class _CustomTensorWrapper:

        def __init__(self, tensor):
            self.tensor = tensor
            self.moved_to = []

        def to(self, device):
            self.moved_to.append(device)
            return _CustomTensorWrapper(self.tensor.to(device))

    t1 = torch.tensor([1.0, 2.0], device="cpu")
    t2 = torch.tensor([3.0, 4.0], device="cpu")

    # defaultdict preserves default_factory (both callable and None)
    dd = defaultdict(list, {"a": t1, "meta": None})
    moved_dd = ds_utils.move_to_device(dd, "meta")
    assert isinstance(moved_dd, defaultdict)
    assert moved_dd.default_factory is list
    assert moved_dd["a"].device.type == "meta"
    assert moved_dd["meta"] is None
    assert moved_dd["missing"] == []
    assert dd["a"].device.type == "cpu"

    dd_none = defaultdict(None, {"a": t1})
    moved_dd_none = ds_utils.move_to_device(dd_none, "cpu")
    assert isinstance(moved_dd_none, defaultdict)
    assert moved_dd_none.default_factory is None

    # OrderedDict, Counter, UserDict, and UserDict subclass with extra attributes (e.g., BatchEncoding-like)
    od = OrderedDict([("first", t1), ("second", t2)])
    moved_od = ds_utils.move_to_device(od, "meta")
    assert isinstance(moved_od, OrderedDict)
    assert list(moved_od.keys()) == ["first", "second"]
    assert moved_od["first"].device.type == "meta"
    assert od["first"].device.type == "cpu"

    cnt = Counter({"hits": 3})
    moved_cnt = ds_utils.move_to_device(cnt, "cpu")
    assert isinstance(moved_cnt, Counter)
    assert moved_cnt["hits"] == 3

    ud = _ExtraAttrUserDict({"x": [t1, t2], "label": "ok"}, tag="keep")
    moved_ud = ds_utils.move_to_device(ud, "meta")
    assert isinstance(moved_ud, _ExtraAttrUserDict)
    assert moved_ud.tag == "keep"
    assert moved_ud.data is not ud.data
    assert moved_ud["x"][0].device.type == "meta"
    assert moved_ud["label"] == "ok"
    assert ud["x"][0].device.type == "cpu"

    seen_values = []
    moved_ud_filtered = ds_utils.move_to_device(
        _ExtraAttrUserDict({"x": [t1, t2], "label": "ok"}, tag="keep"),
        "cpu",
        criterion_func=lambda v: seen_values.append(v) or (torch.is_tensor(v) and v is t1),
    )
    assert isinstance(moved_ud_filtered, _ExtraAttrUserDict)
    assert moved_ud_filtered["x"][0] is t1
    assert moved_ud_filtered["x"][1] is t2
    assert any(v is t1 for v in seen_values) and any(v is t2 for v in seen_values)

    # Custom read-only Mapping and MappingProxyType
    ro = _ReadOnlyMapping({"a": t1})
    moved_ro = ds_utils.move_to_device(ro, "meta")
    assert isinstance(moved_ro, _ReadOnlyMapping)
    assert moved_ro["a"].device.type == "meta"
    assert ro["a"].device.type == "cpu"

    mp = MappingProxyType({"a": t1})
    moved_mp = ds_utils.move_to_device(mp, "meta")
    assert isinstance(moved_mp, MappingProxyType)
    assert moved_mp["a"].device.type == "meta"
    assert mp["a"].device.type == "cpu"

    # Custom .to() wrapper object: moved when permitted, skipped when filtered out by criterion_func
    wrapper = _CustomTensorWrapper(t1)
    moved_wrapper = ds_utils.move_to_device(wrapper, "meta")
    assert isinstance(moved_wrapper, _CustomTensorWrapper)
    assert moved_wrapper.tensor.device.type == "meta"
    assert wrapper.tensor.device.type == "cpu"
    assert wrapper.moved_to == ["meta"]

    skipped_wrapper = _CustomTensorWrapper(t2)
    assert ds_utils.move_to_device(skipped_wrapper, "meta", criterion_func=lambda _: False) is skipped_wrapper
    assert skipped_wrapper.moved_to == []

    allowed_wrapper = _CustomTensorWrapper(t2)
    moved_allowed = ds_utils.move_to_device(allowed_wrapper, "meta", criterion_func=lambda x: x is allowed_wrapper)
    assert isinstance(moved_allowed, _CustomTensorWrapper)
    assert moved_allowed.tensor.device.type == "meta"
    assert allowed_wrapper.moved_to == ["meta"]

    # Object with non-callable .to attribute does not raise AttributeError/TypeError
    non_callable = SimpleNamespace(to="not_a_method")
    assert ds_utils.move_to_device(non_callable, "cpu") is non_callable

    # nn.Module parameters with criterion_func update matching params in-place and leave others intact
    linear = torch.nn.Linear(4, 4)
    weight_ref = linear.weight
    bias_ref = linear.bias
    moved_params = ds_utils.move_to_device(list(linear.parameters()),
                                           "cpu",
                                           criterion_func=lambda p: p is weight_ref)
    assert moved_params[0] is weight_ref
    assert moved_params[1] is bias_ref
    assert ds_utils.move_to_device(linear, "cpu", criterion_func=torch.is_tensor) is linear

    # Real HuggingFace BatchEncoding when transformers is installed
    try:
        from transformers import BatchEncoding
    except ImportError:
        BatchEncoding = None
    if BatchEncoding is not None:
        batch = BatchEncoding({"input_ids": t1.to(torch.long), "attention_mask": t2.to(torch.long)},
                              tensor_type="pt")
        batch["note"] = "keep"
        moved_batch = ds_utils.move_to_device(batch, "meta")
        assert isinstance(moved_batch, BatchEncoding)
        assert moved_batch["input_ids"].device.type == "meta"
        assert moved_batch["note"] == "keep"
        assert batch["input_ids"].device.type == "cpu"


class TestClipGradNorm(DistributedTest):
    world_size = 2

    def test_gather(self):
        param1 = torch.nn.Parameter(torch.Tensor([0]))
        param1.grad = torch.Tensor([1])
        param2 = torch.nn.Parameter(torch.Tensor([0]))
        param2.grad = torch.Tensor([dist.get_rank() + 1])
        # param2 is now MoE parameter
        param2.allreduce = False

        parameters = [param1, param2]

        groups._create_expert_and_data_parallel(2)

        norm = ds_utils.clip_grad_norm_(parameters, max_norm=0.1)
        norm = torch.Tensor([norm]).to(get_accelerator().device_name(dist.get_rank()))
        world_size = dist.get_world_size()
        gathered_norm = [torch.zeros(1).to(get_accelerator().device_name()) for i in range(world_size)]

        dist.all_gather(gathered_norm, norm)

        assert gathered_norm[0] == gathered_norm[1], "norm at rank 0 does not match the norm at rank 1"

    def test_sharded_experts_count_once(self):
        """The global norm must not depend on how experts are spread over ranks.

        Rank-averaging the per-rank norms only reconstructs a global norm when every
        rank holds the same parameters. Under expert parallelism they do not, so the
        four experts below gave sqrt(20) and sqrt(100) averaged to 7.236 instead of
        the sqrt(120) = 10.954 that counting each expert once produces (#8469).
        """
        groups._create_expert_and_data_parallel(2)
        rank = dist.get_rank()
        device = get_accelerator().device_name(rank)

        experts = [torch.full((4, ), float(v)) for v in (1.0, 2.0, 3.0, 4.0)]
        expected = torch.cat(experts).norm(2).item()

        owned = experts[:2] if rank == 0 else experts[2:]
        params = []
        for grad in owned:
            param = torch.nn.Parameter(torch.zeros(4, device=device))
            param.grad = grad.clone().to(device)
            param.allreduce = False
            param.group_name = "ep_size_2"
            params.append(param)

        # A max_norm far above the norm leaves the gradients alone, so this reads the
        # computed norm rather than the clipped result.
        norm = ds_utils.clip_grad_norm_(params, max_norm=1e9)

        assert abs(float(norm) -
                   expected) < 1e-4, (f"global norm {float(norm)} should be {expected} regardless of expert placement")

    def _expert(self, value, device, with_grad=True):
        param = torch.nn.Parameter(torch.zeros(4, device=device))
        if with_grad:
            param.grad = torch.full((4, ), value, device=device)
        param.allreduce = False
        param.group_name = "ep_size_2"
        return param

    def _plain(self, value, device):
        param = torch.nn.Parameter(torch.zeros(4, device=device))
        param.grad = torch.full((4, ), value, device=device)
        return param

    def test_experts_idle_on_one_rank_do_not_deadlock(self):
        """A rank whose experts got no tokens must take the same collectives (#8469).

        Ownership has to be read from the parameters, not the gradients: `p.grad is
        not None` filtering drops an unused expert, and branching on what is left made
        one rank reduce over the expert group while its peer reduced over the data
        parallel group. They then waited on each other.
        """
        groups._create_expert_and_data_parallel(2)
        rank = dist.get_rank()
        device = get_accelerator().device_name(rank)

        expert = self._expert(2.0, device, with_grad=(rank == 0))
        norm = ds_utils.clip_grad_norm_([self._plain(1.0, device), expert], max_norm=1e9)

        # non-expert 2.0 replicated, one expert of norm 4.0 owned by rank 0:
        # sqrt(2**2 + 4**2).
        assert abs(float(norm) - 20**0.5) < 1e-4

    def test_a_rank_owning_no_expert_does_not_deadlock(self):
        """Under pipeline parallelism a rank can hold no expert at all.

        Local ownership then differs in kind rather than in degree, so the branch is
        settled by one all-reduced flag instead of by what this rank happens to hold.
        """
        groups._create_expert_and_data_parallel(2)
        rank = dist.get_rank()
        device = get_accelerator().device_name(rank)

        params = [self._plain(1.0, device)]
        if rank == 0:
            params.append(self._expert(2.0, device))

        norm = ds_utils.clip_grad_norm_(params, max_norm=1e9)
        assert abs(float(norm) - 20**0.5) < 1e-4

    def test_expert_only_inf_norm(self):
        """Nothing replicated leaves no tensor to take a max over; zero is the identity."""
        groups._create_expert_and_data_parallel(2)
        rank = dist.get_rank()
        device = get_accelerator().device_name(rank)

        norm = ds_utils.clip_grad_norm_([self._expert(float(rank + 1), device)], max_norm=1e9, norm_type=float('inf'))

        assert abs(float(norm) - 2.0) < 1e-4

    def test_a_rank_with_no_gradient_at_all_still_gets_the_norm(self):
        """Every local gradient can be absent, expert ones included, and the rank still has to answer."""
        groups._create_expert_and_data_parallel(2)
        rank = dist.get_rank()
        device = get_accelerator().device_name(rank)

        norm = ds_utils.clip_grad_norm_([self._expert(2.0, device, with_grad=(rank == 1))], max_norm=1e9)

        # Only rank 1's expert has a gradient, of norm 4.0, and both ranks report it.
        assert abs(float(norm) - 4.0) < 1e-4

    @pytest.mark.parametrize("case", ["dp_l2", "dp_inf", "mp_inf", "mp_l2", "all_empty", "default_bf16_inf"])
    def test_a_rank_with_no_local_grad_in_non_moe_clip_grad_norm(self, case):
        """A rank with no local gradients must not crash on parameters[0].device or mismatch inf-norm dtype."""
        rank = dist.get_rank()
        device = get_accelerator().device_name(rank)

        if case == "all_empty":
            norm = ds_utils.clip_grad_norm_([], max_norm=1.0)
            assert abs(float(norm)) < 1e-6
            return

        if case == "default_bf16_inf":
            p = torch.nn.Parameter(torch.zeros(4, device=device, dtype=torch.float32))
            if rank == 1:
                p.grad = torch.full((4, ), 257.0, device=device, dtype=torch.float32)
            prev_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                norm = ds_utils.clip_grad_norm_([p], max_norm=1e9, norm_type=float('inf'))
            finally:
                torch.set_default_dtype(prev_dtype)
            assert norm.dtype == torch.float32
            assert abs(float(norm) - 128.5) < 1e-4
            return

        p = torch.nn.Parameter(torch.zeros(4, device=device))
        if rank == 1:
            p.grad = torch.full((4, ), 2.0, device=device)

        if case == "dp_l2":
            norm = ds_utils.clip_grad_norm_([p], max_norm=1e9)
            assert abs(float(norm) - 2.0) < 1e-4
            return

        if case == "dp_inf":
            norm = ds_utils.clip_grad_norm_([p], max_norm=1e9, norm_type=float('inf'))
            assert abs(float(norm) - 1.0) < 1e-4
            return

        class _MinimalMPU:

            def __init__(self, group, mp_rank):
                self._group = group
                self._mp_rank = mp_rank

            def get_model_parallel_group(self):
                return self._group

            def get_model_parallel_rank(self):
                return self._mp_rank

        mpu = _MinimalMPU(dist.new_group(ranks=[0, 1]), rank)
        p.model_parallel = True

        if case == "mp_inf":
            norm = ds_utils.clip_grad_norm_([p], max_norm=1e9, norm_type=float('inf'), mpu=mpu)
            assert abs(float(norm) - 2.0) < 1e-4
            return

        norm = ds_utils.clip_grad_norm_([p], max_norm=2.0, mpu=mpu)
        assert abs(float(norm) - 4.0) < 1e-4
        if rank == 1:
            expected_grad = torch.full((4, ), 2.0 * (2.0 / (4.0 + 1e-6)), device=device)
            torch.testing.assert_close(p.grad, expected_grad, atol=1e-5, rtol=1e-5)

    def test_expert_groups_are_visited_in_registry_order(self, monkeypatch):
        """Ranks owning different expert groups must still walk the groups in one order."""
        groups._create_expert_and_data_parallel(2)
        groups._create_expert_and_data_parallel(1)
        rank = dist.get_rank()
        device = get_accelerator().device_name(rank)

        visited = []
        real = ds_utils.get_norm_with_moe_layers

        def spy(non_expert_norm, mpu, expert_tensors, norm_type=2):
            visited.append(list(expert_tensors))
            return real(non_expert_norm, mpu=mpu, expert_tensors=expert_tensors, norm_type=norm_type)

        monkeypatch.setattr(ds_utils, "get_norm_with_moe_layers", spy)

        expert = self._expert(2.0, device)
        expert.group_name = "ep_size_2" if rank == 0 else "ep_size_1"
        ds_utils.clip_grad_norm_([expert], max_norm=1e9)

        assert visited == [["ep_size_1", "ep_size_2"]]

    def test_clipped_val(self):
        max_norm = 0.1

        def test_params():
            param1 = torch.nn.Parameter(torch.Tensor([0]))
            param1.grad = torch.Tensor([1])
            param2 = torch.nn.Parameter(torch.Tensor([0]))
            param2.grad = torch.Tensor([1])
            return [param1, param2]

        # This assumes gradients are same on all the ranks and doesn't consider multiple ranks
        params_expected = test_params()
        torch.nn.utils.clip_grad_norm_(params_expected, max_norm)

        params_actual = test_params()
        ds_utils.clip_grad_norm_(params_actual, max_norm=max_norm)

        # This can be allclose
        assert torch.equal(params_expected[0].grad, params_actual[0].grad)
        assert torch.equal(params_expected[1].grad, params_actual[1].grad)


class _OneMoELayer(torch.nn.Module):
    """A dense layer, then one expert per rank behind a gate."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.dense = torch.nn.Linear(hidden_dim, hidden_dim)
        expert = torch.nn.Linear(hidden_dim, hidden_dim)
        # k=2 sends every token to both experts, so each rank's expert gets a gradient.
        self.moe = MoE(hidden_size=hidden_dim, expert=expert, num_experts=2, ep_size=2, k=2, capacity_factor=2.0)

    def forward(self, x):
        output, _, _ = self.moe(self.dense(x))
        return output.pow(2).mean()


class TestClipFp32GradientsThroughEngine(DistributedTest):
    """The clip `DeepSpeedEngine.step()` applies in an fp32 run without ZeRO, with experts on two ranks.

    `clip_grad_norm_` returns its norm and the engine drops it, so the norm is read from its effect. With
    plain SGD the update is `lr * clip_coef * grad`, and the coefficient has to come from the norm of every
    gradient with each expert counted once, not from the ranks' own norms averaged.
    """

    world_size = 2

    def test_the_update_is_clipped_by_the_global_norm(self):
        hidden_dim, max_norm, lr = 8, 1e-3, 1.0
        torch.manual_seed(0)
        model = _OneMoELayer(hidden_dim)
        param_group = {'params': list(model.parameters()), 'name': 'all'}
        optimizer = torch.optim.SGD(split_params_into_different_moe_groups_for_optimizer(param_group), lr=lr)
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_clipping": max_norm,
            "zero_optimization": {
                "stage": 0
            }
        }
        engine, _, _, _ = deepspeed.initialize(config=config, model=model, optimizer=optimizer)

        # A different loss scale on each rank gives the two experts gradients of different size.
        rank = dist.get_rank()
        generator = torch.Generator().manual_seed(100 + rank)
        x = torch.randn(2, 4, hidden_dim, generator=generator).to(engine.device)
        engine.backward(engine(x) * (1 + 3 * rank))

        params = list(engine.module.parameters())
        dense = [p for p in params if not is_moe_param(p)]
        experts = [p for p in params if is_moe_param(p)]
        assert dense and experts
        dense_sq = torch.stack([p.grad.float().pow(2).sum() for p in dense]).sum()
        expert_sq = torch.stack([p.grad.float().pow(2).sum() for p in experts]).sum()

        # The oracle counts a dense gradient once because it is the same on both ranks, and an expert once
        # because each rank owns a different one.
        dense_on_every_rank = dense_sq.clone()
        dist.all_reduce(dense_on_every_rank, op=dist.ReduceOp.MIN)
        assert torch.equal(dense_on_every_rank, dense_sq), "dense gradients should match across ranks"
        all_experts_sq = expert_sq.clone()
        dist.all_reduce(all_experts_sq)
        true_norm = (dense_sq + all_experts_sq).sqrt().item()

        # Averaging the ranks' own norms is the answer this test exists to rule out, so it has to differ.
        own_norm = (dense_sq + expert_sq).sqrt()
        dist.all_reduce(own_norm)
        averaged_norm = own_norm.item() / dist.get_world_size()
        assert true_norm > 5 * max_norm, "the clip must be active for this to say anything"
        assert abs(averaged_norm - true_norm) > 0.05 * true_norm, "the two norms must be distinguishable"

        clip_coef = max_norm / (true_norm + 1e-6)
        before = [p.detach().clone() for p in params]
        grads = [p.grad.detach().clone() for p in params]
        engine.step()

        for p, start, grad in zip(params, before, grads):
            torch.testing.assert_close(p.detach(), start - lr * clip_coef * grad, rtol=1e-4, atol=1e-6)


class TestClipGradNormPNorm(DistributedTest):
    # world_size 1 so this runs wherever the suite runs; the bug is in the per-rank
    # recombination of the norms, which is independent of the group size.
    world_size = 1

    @pytest.mark.parametrize("norm_type", [1, 2, 3])
    def test_matches_torch(self, norm_type):
        # The p-norm over all gradients is (sum_i ||g_i||_p ** p) ** (1/p). Squaring the
        # per-parameter norms computes that only for p == 2, which is the control here.
        def test_params():
            param1 = torch.nn.Parameter(torch.zeros(2))
            param1.grad = torch.Tensor([3.0, -4.0])
            param2 = torch.nn.Parameter(torch.zeros(1))
            param2.grad = torch.Tensor([2.0])
            return [param1, param2]

        max_norm = 1.0
        params_expected = test_params()
        expected_norm = torch.nn.utils.clip_grad_norm_(params_expected, max_norm, norm_type=norm_type)

        params_actual = test_params()
        actual_norm = ds_utils.clip_grad_norm_(params_actual, max_norm=max_norm, norm_type=norm_type)

        assert torch.allclose(actual_norm.float().cpu(), expected_norm.float().cpu())
        for expected, actual in zip(params_expected, params_actual):
            assert torch.allclose(actual.grad, expected.grad)


class TestGlobalNormMoEGroup(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("norm_type", [2, float("inf")])
    @pytest.mark.parametrize("kind", ["pair", "single", "none"])
    def test(self, norm_type, kind):
        rank = dist.get_rank()
        if kind == "none":
            moe_ep_group = None
        elif kind == "pair":
            moe_ep_group = dist.new_group([0, 1])
        else:
            moe_ep_group = [dist.new_group([r]) for r in range(self.world_size)][rank]
        local = 3.0 if rank == 0 else 4.0
        grads = [torch.tensor([local], device=get_accelerator().device_name())]

        norm = ds_utils.get_global_norm_of_tensors(grads, norm_type=norm_type, moe_ep_group=moe_ep_group)

        # Expert norms combine across the expert-parallel group only: 3-4-5 for the 2-norm, 4 for the
        # max norm. Without expert parallelism, None must not reduce over the world group.
        if kind == "pair":
            expected = 5.0 if norm_type == 2 else 4.0
        else:
            expected = local
        assert norm.item() == pytest.approx(expected)


class _NormModelParallelUnit:

    def __init__(self, model_parallel_group, data_parallel_group=None):
        self.model_parallel_group = model_parallel_group
        self.data_parallel_group = data_parallel_group

    def get_model_parallel_group(self):
        return self.model_parallel_group

    def get_model_parallel_rank(self):
        return dist.get_rank(self.model_parallel_group)

    def get_model_parallel_world_size(self):
        return dist.get_world_size(self.model_parallel_group)

    def get_data_parallel_group(self):
        return self.data_parallel_group

    def get_data_parallel_rank(self):
        return dist.get_rank(self.data_parallel_group)

    def get_data_parallel_world_size(self):
        return dist.get_world_size(self.data_parallel_group)


class TestGlobalNormEmptyInput(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("parallelism", ["model", "expert", "none"])
    @pytest.mark.parametrize("input_case",
                             ["nonempty", "one_empty", "all_empty", "one_zero_tensor", "all_zero_tensors", "mixed"])
    def test(self, parallelism, input_case):
        rank = dist.get_rank()
        parallel_group = dist.new_group([0, 1])
        kwargs = {}
        if parallelism == "model":
            kwargs["mpu"] = _NormModelParallelUnit(parallel_group)
        elif parallelism == "expert":
            kwargs["moe_ep_group"] = parallel_group

        local_values = [3.0, -4.0] if rank == 0 else [12.0]
        if input_case in ("all_empty", "all_zero_tensors") or (input_case in ("one_empty", "one_zero_tensor")
                                                               and rank == 1):
            local_values = []
        tensors = [torch.tensor(local_values, device=get_accelerator().current_device_name())] if local_values else []
        if input_case in ("one_zero_tensor", "all_zero_tensors", "mixed"):
            tensors.insert(0, torch.empty(0, device=get_accelerator().current_device_name()))
        expected_norms = [0.0, 0.0, 0.0, 0.0]
        if local_values:
            expected_norms = [7.0, 5.0, 91.0**(1.0 / 3.0), 4.0] if rank == 0 else [12.0] * 4
        if parallelism != "none" and input_case not in ("all_empty", "all_zero_tensors"):
            expected_norms = ([19.0, 13.0, 1819.0**(1.0 / 3.0), 12.0]
                              if input_case in ("nonempty", "mixed") else [7.0, 5.0, 91.0**(1.0 / 3.0), 4.0])

        for norm_type, expected in zip([1, 2, 3, float("inf")], expected_norms):
            norm = ds_utils.get_global_norm_of_tensors(tensors, norm_type=norm_type, **kwargs)
            assert norm.item() == pytest.approx(expected)
            assert norm.dtype == torch.float32
            assert norm.ndim == 0
            assert norm.device == torch.device(get_accelerator().current_device_name())
            assert not norm.requires_grad


class TestInfNormKeepsNaNAcrossRanks(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("nan_rank", [0, 1])
    def test(self, nan_rank):
        """A NaN on either rank must read as an invalid infinity norm on every rank."""
        rank = dist.get_rank()
        device = get_accelerator().current_device_name()
        mpu = _NormModelParallelUnit(dist.get_world_group())
        kwargs = dict(norm_type=float("inf"), mpu=mpu)

        values = [1.0, 2.0, float("nan") if rank == nan_rank else 3.0]
        param = torch.nn.Parameter(torch.tensor(values, device=device))
        param.grad = param.detach().clone()

        # The three getters report an invalid norm as -1.
        assert ds_utils.get_weight_norm([param], **kwargs) == -1
        assert ds_utils.get_flattened_grad_norm([param], **kwargs) == -1
        assert ds_utils.get_global_norm_of_tensors([param.grad], **kwargs).item() == -1
        # A NaN in a later parameter must not be lost to Python's max().
        later_param = torch.nn.Parameter(torch.tensor(values, device=device))
        later_param.grad = later_param.detach().clone()
        # The finite parameter stays on the CPU, so accelerator runs also cover mixed devices.
        finite_param = torch.nn.Parameter(torch.full((3, ), 9.0))
        finite_param.grad = finite_param.detach().clone()
        assert ds_utils.get_weight_norm([finite_param, later_param], **kwargs) == -1
        assert ds_utils.get_flattened_grad_norm([finite_param, later_param], **kwargs) == -1

        # clip_grad_norm_ returns the invalid norm itself, which is now inf on every rank.
        assert not torch.isfinite(ds_utils.clip_grad_norm_([param], max_norm=1.0, **kwargs)).item()


class TestGlobalNormIterable(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("input_case", ["nonempty", "empty", "zero_tensor", "mixed"])
    def test(self, input_case):
        for device in ["cpu", get_accelerator().current_device_name()]:
            tensors = [torch.tensor([3.0, -4.0], device=device, requires_grad=True)
                       ] if input_case in ("nonempty", "mixed") else []
            if input_case in ("zero_tensor", "mixed"):
                tensors.insert(0, torch.empty(0, device=device))
            for norm_type, nonempty_expected in [(1, 7.0), (2, 5.0), (3, 91.0**(1.0 / 3.0)), (float("inf"), 4.0)]:
                norm = ds_utils.get_global_norm_of_tensors((tensor for tensor in tensors), norm_type=norm_type)
                assert norm.item() == pytest.approx(nonempty_expected if input_case in ("nonempty", "mixed") else 0.0)
                expected_device = tensors[0].device if tensors else torch.device(
                    get_accelerator().current_device_name())
                assert norm.device == expected_device
                assert norm.dtype == torch.float32
                assert norm.ndim == 0
                assert not norm.requires_grad


class TestBF16EmptyNormRank(DistributedTest):
    world_size = 2

    def test(self):
        if torch.bfloat16 not in get_accelerator().supported_dtypes():
            pytest.skip("requires bfloat16 support")
        model_parallel_group = dist.new_group([0, 1])
        data_parallel_group = [dist.new_group([rank]) for rank in range(self.world_size)][dist.get_rank()]
        mpu = _NormModelParallelUnit(model_parallel_group, data_parallel_group)
        model = torch.nn.Linear(2, 1, bias=False)
        torch.nn.init.ones_(model.weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "bf16": {
                "enabled": True
            },
            "data_types": {
                "grad_accum_dtype": "fp32"
            },
            "zero_optimization": {
                "stage": 1
            },
            "zero_allow_untested_optimizer": True,
            "gradient_clipping": 1.0,
        }
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config, mpu=mpu)
        try:
            assert isinstance(engine.optimizer, BF16_Optimizer)
            inputs = torch.tensor([[3.0, 4.0]], device=engine.device, dtype=torch.bfloat16)
            engine.backward(engine(inputs).sum())
            # Replicated parameters contribute to the norm only on tensor-parallel rank zero.
            norm_grads, _ = engine.optimizer.get_grads_for_norm()
            assert len(norm_grads) == (1 if dist.get_rank() == 0 else 0)
            engine.step()
            assert engine.get_global_grad_norm().item() == pytest.approx(5.0)
            expected = torch.tensor([[0.94, 0.92]], device=engine.device, dtype=torch.bfloat16)
            torch.testing.assert_close(engine.module.weight, expected, rtol=0, atol=0)
        finally:
            engine.destroy()


@pytest.mark.parametrize("check_using_norm", [(False), (True)])
class TestCheckOverflow(DistributedTest):
    world_size = 2

    def test(self, check_using_norm):
        groups._create_expert_and_data_parallel(2)

        param1 = torch.nn.Parameter(torch.Tensor([0]))
        param1.grad = torch.Tensor([1])
        param2 = torch.nn.Parameter(torch.Tensor([0]))
        if dist.get_rank() == 0:
            param2.grad = torch.Tensor([1])
        else:
            param2.grad = torch.Tensor([float("inf")])
        param2.allreduce = False
        # param2 is now MoE parameter
        parameters = [param1, param2]
        if check_using_norm:
            grads_group_flat = [_flatten_dense_tensors([p.grad for p in parameters])]
            norm = ds_utils.get_weight_norm(grads_group_flat)
            overflow_checker = ds_utils.CheckOverflow([parameters])
            overflow = overflow_checker.check_using_norm([norm], reduce_overflow=False)
        else:
            overflow_checker = ds_utils.CheckOverflow([parameters])
            overflow = overflow_checker.check()
        assert overflow


@pytest.mark.skipif(not hasattr(torch.autograd.graph, "_get_grad_fn_or_grad_acc"),
                    reason="requires torch.autograd.graph._get_grad_fn_or_grad_acc")
def test_count_used_parameters_enables_grad_for_grad_acc_lookup(monkeypatch):
    """count_used_parameters_in_backward should enable grad for grad-acc lookup."""
    param = torch.nn.Parameter(torch.tensor([1.0], requires_grad=True))
    seen: Dict[str, int] = {"lookup_calls": 0}
    original_getter = torch.autograd.graph._get_grad_fn_or_grad_acc

    def _require_grad_enabled(t):
        seen["lookup_calls"] += 1
        if not torch.is_grad_enabled():
            raise RuntimeError("grad mode must be enabled for grad-acc lookup")
        return original_getter(t)

    monkeypatch.setattr(torch.autograd.graph, "_get_grad_fn_or_grad_acc", _require_grad_enabled)

    def _hook(grad):
        seen["count"] = ds_utils.count_used_parameters_in_backward([param])
        return grad

    param.register_hook(_hook)
    loss = (param * 2.0).sum()
    loss.backward()
    assert seen["lookup_calls"] > 0
    assert "count" in seen
