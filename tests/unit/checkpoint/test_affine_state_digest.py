# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Digests of training state must not depend on how a parameter is split, and must change with any of its bits."""

import random
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.affine import (AffinePiece, ParamAffineMap, block_gather_map, contiguous_split_map,
                                         nest_affine_maps, replicated_map, sub_param_map)
from deepspeed.checkpoint import affine_state_check, affine_state_digest
from deepspeed.checkpoint.affine_state_check import AffineStateCheck
from deepspeed.checkpoint.affine_state_digest import BASE, MODULUS, Digest, StateDigester, locate_change
from deepspeed.checkpoint.zero_affine import (zero_optimizer_storage_affine_maps, zero_optimizer_storage_shard,
                                              zero_storage_affine_map)
from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer
from deepspeed.moe.layer import MoE
from deepspeed.ops.op_builder import CPUAdamBuilder
from deepspeed.runtime.rollout.zero3_repartition import TrainerMPU, Zero3Repartition
from deepspeed.runtime.zero.offload_states import offload_adam_states, reload_adam_states
from deepspeed.utils import safe_get_full_fp32_param, safe_get_full_optimizer_state
from unit.common import DistributedTest

DTYPES = [torch.bfloat16, torch.float16, torch.float32, torch.float64, torch.int8]


def random_bits(shape, dtype, seed=0):
    """A tensor of ``dtype`` whose bytes are random, so NaNs, infinities and negative zeros occur too."""
    numel = torch.Size(shape).numel()
    size = torch.empty((), dtype=dtype).element_size()
    raw = torch.randint(0, 256, (numel * size, ), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))
    return raw.view(dtype).reshape(shape)


def words_of(tensor):
    """The signed 16-bit words of ``tensor`` in row-major order, or its bytes for a one-byte dtype."""
    word_type = torch.int8 if tensor.element_size() == 1 else torch.int16
    return tensor.contiguous().view(-1).view(word_type).tolist()


def defined_digest(tensor):
    """The digest as documented, with Python's integers and no shards."""
    words = words_of(tensor)
    keyed = 0
    for word in reversed(words):
        keyed = (keyed * BASE + word) % MODULUS
    return Digest(sum(words) % MODULUS, keyed)


def shards_of(affine_map, full):
    """What every rank of ``affine_map`` stores of ``full``, as flat tensors."""
    flat = full.contiguous().view(-1)
    shards = {}
    for rank, shape in affine_map.shard_shapes.items():
        shard = torch.empty(torch.Size(shape).numel(), dtype=full.dtype)
        for piece in affine_map.pieces_by_rank[rank]:
            piece.dest_view(shard).copy_(piece.source_view(flat))
        shards[rank] = shard
    return shards


def parts_of(maps, shards):
    """``{rank: its part}``: no rank computes anything from another's shard ``shards[name][rank]``."""
    ranks = {rank for shard_by_rank in shards.values() for rank in shard_by_rank}
    return {
        rank:
        StateDigester(maps, rank).local({
            name: shard_by_rank[rank]
            for name, shard_by_rank in shards.items() if rank in shard_by_rank
        })
        for rank in ranks
    }


def reduced(parts):
    """What two all-reduces over the ranks give them: the sum of their sums and the maximum of their copies."""
    return (torch.stack([part.sums.cpu() for part in parts.values()]).sum(0),
            torch.stack([part.copies.cpu() for part in parts.values()]).amax(0))


def digest_of(affine_map, shards):
    maps = {'p': affine_map}
    result = StateDigester(maps, 0).combine(*reduced(parts_of(maps, {'p': shards})))
    assert not result.differing
    return result.digests['p']


def zero3_inside(layout, world_size):
    """``layout`` with every tensor-parallel shard partitioned by ZeRO-3 over ``world_size`` data-parallel ranks."""
    tp_size = len(layout.shard_shapes)
    storage = {}
    for tp_rank, shape in layout.shard_shapes.items():
        numel = torch.Size(shape).numel()
        holders = [tp_rank + dp_rank * tp_size for dp_rank in range(world_size)]
        storage[tp_rank] = zero_storage_affine_map(numel, holders, partition_numel=-(-numel // world_size))
    return nest_affine_maps(layout, storage)


SHAPE = (12, 10)
LAYOUTS = {
    'replicas': replicated_map(SHAPE, 3),
    'zero3': zero_storage_affine_map(120, [2, 0, 1], partition_numel=41),
    'rows': contiguous_split_map(SHAPE, [5, 7], partition_dim=0),
    'uneven_columns': contiguous_split_map(SHAPE, [3, 1, 6], partition_dim=1),
    'fused_columns': sub_param_map(SHAPE, [4, 6], [[2, 2], [3, 3]], partition_dim=1),
    'blocks': block_gather_map(SHAPE, {
        0: [3, 0],
        1: [1, 2]
    }, 3, partition_dim=0),
    'transposed': ParamAffineMap(SHAPE, {0: (10, 12)}, {0: [AffinePiece(SHAPE, 0, (10, 1), 0, (1, 12), [0])]}),
    'rows_zero3': zero3_inside(contiguous_split_map(SHAPE, [5, 7], partition_dim=0), 3),
    'columns_zero3': zero3_inside(contiguous_split_map(SHAPE, [3, 1, 6], partition_dim=1), 2),
}


@pytest.fixture(params=[True, False], ids=['float64', 'integers'])
def arithmetic(request, monkeypatch):
    """Both ways to add up the words: in float64, and in integers on a device without it."""
    monkeypatch.setattr(affine_state_digest, '_has_float64', lambda device: request.param)


@pytest.mark.parametrize('dtype', DTYPES, ids=str)
@pytest.mark.parametrize('layout', LAYOUTS)
def test_every_layout_gives_the_defined_digest(layout, dtype, arithmetic):
    full = random_bits(SHAPE, dtype)

    assert digest_of(LAYOUTS[layout], shards_of(LAYOUTS[layout], full)) == defined_digest(full)


def test_one_digester_for_parameters_of_every_layout(arithmetic):
    # They all have the same size, but their words lie at different distances.
    whole = {name: random_bits(SHAPE, torch.bfloat16, seed) for seed, name in enumerate(LAYOUTS)}
    shards = {name: shards_of(affine_map, whole[name]) for name, affine_map in LAYOUTS.items()}

    result = StateDigester(LAYOUTS, 0).combine(*reduced(parts_of(LAYOUTS, shards)))

    assert result.digests == {name: defined_digest(full) for name, full in whole.items()}


# 70,000 fp32 elements are more words than one dot product covers, and 2 x 3,000,000 more than are widened at a time.
@pytest.mark.parametrize('shape, layout', [
    ((70000, ), replicated_map((70000, ), 1)),
    ((3, 70001), contiguous_split_map((3, 70001), [1, 70000], partition_dim=1)),
    ((40000, 7), zero3_inside(contiguous_split_map((40000, 7), [3, 4], partition_dim=1), 3)),
    ((2, 3000000), contiguous_split_map((2, 3000000), [1, 1], partition_dim=0)),
],
                         ids=['one_run', 'wide_rows', 'many_rows', 'many_chunks'])
def test_sizes_past_one_block(shape, layout, arithmetic):
    full = random_bits(shape, torch.float32)

    assert digest_of(layout, shards_of(layout, full)) == defined_digest(full)


@pytest.mark.parametrize('word', [-2**15, 2**15 - 1])
def test_the_largest_words_do_not_overflow(word, arithmetic):
    full = torch.full((1 << 20, ), word, dtype=torch.int16).view(torch.bfloat16)

    assert digest_of(replicated_map(full.shape, 1), {0: full}) == defined_digest(full)


@pytest.mark.parametrize('words_at_once', [4, affine_state_digest._CHUNK_WORDS])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16], ids=str)
@pytest.mark.parametrize('layout', LAYOUTS)
def test_a_shard_digested_as_rounded_has_the_digest_of_the_rounded_copy(layout, dtype, words_at_once, arithmetic,
                                                                        monkeypatch):
    monkeypatch.setattr(affine_state_digest, '_CHUNK_WORDS', words_at_once)
    full = 100 * torch.randn(SHAPE, generator=torch.Generator().manual_seed(0))
    maps = {'p': LAYOUTS[layout]}

    parts = {
        rank: StateDigester(maps, rank).local({'p': shard}, rounded_to={'p': dtype})
        for rank, shard in shards_of(LAYOUTS[layout], full).items()
    }

    digests = StateDigester(maps, 0).combine(*reduced(parts)).digests
    assert digests == {'p': defined_digest(full.to(dtype))}


class LargestNewTensor(TorchDispatchMode):
    """Records the size in bytes of the largest tensor that an operation allocates."""

    def __init__(self):
        super().__init__()
        self.size = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        given = {arg.untyped_storage().data_ptr() for arg in tree_leaves((args, kwargs)) if torch.is_tensor(arg)}
        for made in tree_leaves(result):
            if torch.is_tensor(made) and made.untyped_storage().data_ptr() not in given:
                self.size = max(self.size, made.untyped_storage().nbytes())
        return result


@pytest.mark.parametrize('order', ['packed', 'transposed'])
def test_scratch_memory_does_not_grow_with_the_shard(order, arithmetic, monkeypatch):
    # A row of the parameter is one block.
    monkeypatch.setattr(affine_state_digest, '_BLOCK_WORDS', 1 << 10)
    monkeypatch.setattr(affine_state_digest, '_CHUNK_WORDS', 1 << 12)
    shape = (640, 512)
    dest_strides, stored_shape = ((512, 1), shape) if order == 'packed' else ((1, 640), (512, 640))
    layout = ParamAffineMap(shape, {0: stored_shape}, {0: [AffinePiece(shape, 0, (512, 1), 0, dest_strides, [0])]})
    full = random_bits(shape, torch.float32)
    shard = shards_of(layout, full)[0]
    digester = StateDigester({'p': layout}, 0)
    digester.local({'p': shard})  # prepares the weights

    with LargestNewTensor() as largest:
        part = digester.local({'p': shard})

    assert digester.combine(part.sums, part.copies).digests == {'p': defined_digest(full)}
    # A chunk is widened to eight bytes a word.
    assert largest.size <= 8 * (1 << 12)


def test_a_flipped_bit_is_noticed_and_located():
    layout = LAYOUTS['columns_zero3']
    full = random_bits(SHAPE, torch.float32)
    shards = shards_of(layout, full)
    before = digest_of(layout, shards)
    rng = random.Random(0)
    for _ in range(200):
        rank = rng.choice([rank for rank, shard in shards.items() if shard.numel()])
        words = shards[rank].view(torch.int16)
        position, bit = rng.randrange(words.numel()), rng.randrange(16)
        original = int(words[position])
        words[position] = torch.tensor(original).to(torch.int16) ^ torch.tensor(1 << bit).to(torch.int16)
        changed = layout.rebuild(shards)

        located = locate_change(before, digest_of(layout, shards), 2 * full.numel())

        differing = [i for i, (old, new) in enumerate(zip(words_of(full), words_of(changed))) if old != new]
        assert differing == [located[0]]
        assert located[1] == words_of(changed)[located[0]] - words_of(full)[located[0]]
        words[position] = original


def test_several_changes_are_not_mistaken_for_one():
    full = random_bits(SHAPE, torch.float32)
    layout = replicated_map(SHAPE, 1)
    before = digest_of(layout, {0: full.view(-1)})
    changed = full.clone().view(-1)
    changed.view(torch.int16)[[5, 40]] += 1

    after = digest_of(layout, {0: changed})

    assert after != before
    assert locate_change(before, after, 2 * full.numel()) is None


def test_the_same_values_in_other_places_are_noticed():
    layout = contiguous_split_map(SHAPE, [6, 6], partition_dim=0)
    shards = shards_of(layout, random_bits(SHAPE, torch.bfloat16))
    before = digest_of(layout, shards)

    after = digest_of(layout, {0: shards[1], 1: shards[0]})

    assert after.total == before.total
    assert after.keyed != before.keyed


def test_the_ranks_whose_copies_differ_are_named():
    # Two tensor-parallel shards, each held by two ranks: 0 and 2, 1 and 3.
    layout = contiguous_split_map(SHAPE, [5, 5], partition_dim=1)
    affine_map = nest_affine_maps(
        layout, {tp_rank: zero_storage_affine_map(60, [tp_rank, tp_rank + 2])
                 for tp_rank in range(2)})
    full = random_bits(SHAPE, torch.bfloat16)
    maps = {'damaged': affine_map, 'sound': affine_map}
    shards = {name: shards_of(affine_map, full) for name in maps}
    shards['damaged'][3][7] = 0.5

    parts = parts_of(maps, shards)
    digester = StateDigester(maps, 0)
    result = digester.combine(*reduced(parts))

    assert result.digests == {'sound': defined_digest(full)}
    sums, _ = reduced(parts)
    disagreement, = digester.disagreements(result.differing, sums, {
        rank: part.copies[result.differing]
        for rank, part in parts.items()
    })
    assert disagreement.name == 'damaged'
    # With rank 1's copy it is still the parameter it was, and with rank 3's the changed one.
    changed = full.clone()
    changed[1, 7] = 0.5
    assert disagreement.by_rank == {1: defined_digest(full), 3: defined_digest(changed)}


@pytest.mark.parametrize('damaged_rank', range(3))
@pytest.mark.parametrize('damage', ['larger', 'smaller', 'two_swapped'])
def test_one_copy_that_differs_is_noticed_whichever_it_is(damaged_rank, damage):
    # The odd copy may have the largest digest or the smallest one, and may belong to the rank that counts for the sum.
    full = random_bits(SHAPE, torch.bfloat16)
    shards = {rank: full.clone().view(-1) for rank in range(3)}
    if damage == 'two_swapped':
        shards[damaged_rank][[3, 90]] = shards[damaged_rank][[90, 3]]
    else:
        for rank, shard in shards.items():
            shard[7] = 1.0 if (rank == damaged_rank) == (damage == 'larger') else 0.0
    assert words_of(shards[damaged_rank]) != words_of(shards[(damaged_rank + 1) % 3])
    maps = {'p': LAYOUTS['replicas']}

    result = StateDigester(maps, 0).combine(*reduced(parts_of(maps, {'p': shards})))

    assert result.digests == {}
    assert len(result.differing) == 1


@pytest.mark.parametrize('partitioned', [True, False])
def test_a_rank_sends_no_more_when_there_are_more_ranks(partitioned):
    full = random_bits((5000, ), torch.float32)
    sent = {}
    for world_size in (4, 100):
        partition_numel = 5000 // world_size if partitioned else None
        maps = {'p': zero_storage_affine_map(5000, range(world_size), partition_numel)}
        parts = parts_of(maps, {'p': shards_of(maps['p'], full)})
        # Digests are below 2**61, so a plain sum of those of 100 ranks would overflow.
        assert StateDigester(maps, 0).combine(*reduced(parts)).digests == {'p': defined_digest(full)}
        sent[world_size] = {part.sums.numel() + part.copies.numel() for part in parts.values()}

    assert sent[4] == sent[100]


def test_a_scaled_copy_has_no_common_digest():
    affine_map = replicated_map(SHAPE, 2, scale=0.5)
    with pytest.raises(NotImplementedError, match='scaled'):
        StateDigester({'p': affine_map}, 0).local({'p': torch.zeros(120)})


class TestShardsOnTwoDevices(DistributedTest):
    # Runs in a process of its own, because CUDA can't start again in the one that pytest --forked makes.
    world_size = 1
    init_distributed = False

    @pytest.mark.skipif(get_accelerator().device_name() == 'cpu', reason='needs an accelerator beside the host')
    def test_shards_on_the_host_and_on_the_device_add_up(self):
        affine_map = LAYOUTS['replicas']
        shards = {
            name: random_bits(SHAPE, torch.float32, seed).view(-1)
            for seed, name in enumerate(['host', 'device'])
        }
        maps = {name: affine_map for name in shards}
        placed = {'host': shards['host'], 'device': shards['device'].to(get_accelerator().current_device_name())}

        parts = {rank: StateDigester(maps, rank).local(placed) for rank in range(3)}

        digests = StateDigester(maps, 0).combine(*reduced(parts)).digests
        assert digests == {name: defined_digest(shard) for name, shard in shards.items()}

    @pytest.mark.skipif(get_accelerator().device_name() == 'cpu', reason='needs an accelerator')
    def test_large_sums_are_exact_on_the_device(self):
        # On Apple GPUs, torch 2.12 adds up 16-bit integers in float32, which is exact only up to 2**24.
        full = torch.full((4097, ), 2**15 - 1, dtype=torch.int16).view(torch.bfloat16)

        digest = digest_of(replicated_map(full.shape, 1), {0: full.to(get_accelerator().current_device_name())})

        assert digest == defined_digest(full)


def test_new_shards_need_no_new_digester():
    layout = LAYOUTS['rows_zero3']
    digester = StateDigester({'p': layout}, 1)
    for seed, dtype in enumerate([torch.float32, torch.float32, torch.bfloat16]):
        shard = shards_of(layout, random_bits(SHAPE, dtype, seed))[1]
        fresh = StateDigester({'p': layout}, 1).local({'p': shard})
        again = digester.local({'p': shard})
        assert torch.equal(again.sums, fresh.sums) and torch.equal(again.copies, fresh.copies)


def test_digesters_that_share_their_weights_compute_the_same():
    layout = LAYOUTS['rows_zero3']
    shard = shards_of(layout, random_bits(SHAPE, torch.float32))[1]
    alone = StateDigester({'p': layout}, 1).local({'p': shard})
    weights, kept = {}, []
    for _ in range(2):
        shared = StateDigester({'p': layout}, 1, weights).local({'p': shard})
        assert torch.equal(shared.sums, alone.sums) and torch.equal(shared.copies, alone.copies)
        kept.append(len(weights))

    # A schedule that checks a part of the state at a time makes one digester per part.
    assert kept[0] == kept[1] > 0


class TwoLayers(torch.nn.Module):
    """Its parameters split unevenly over four ranks, and the bias of the last layer leaves some without any of it."""

    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(33, 17)
        self.last = torch.nn.Linear(17, 3)

    def forward(self, x):
        return self.last(self.first(x)).float().pow(2).mean()


TWO_TENSOR_PARALLEL_RANKS = {
    'autotp_size': 2,
    'partition_config': {
        'use_default_specs':
        False,
        'layer_specs': [{
            'patterns': [r'.*first\.weight$'],
            'partition_type': 'column'
        }, {
            'patterns': [r'.*last\.weight$'],
            'partition_type': 'row'
        }]
    }
}


def engine_of(stage, dtype=torch.bfloat16, mpu=None, param_groups=None, **config):
    torch.manual_seed(0)
    model = TwoLayers()
    params = list(model.parameters()) if param_groups is None else param_groups(model)
    config = {
        'train_micro_batch_size_per_gpu': 1,
        'optimizer': {
            'type': 'Adam',
            'params': {
                'lr': 1e-2,
                'torch_adam': True
            }
        },
        'bf16': {
            'enabled': dtype == torch.bfloat16
        },
        'zero_optimization': {
            'stage': stage
        },
        **config
    }
    engine, *_ = deepspeed.initialize(model=model, model_parameters=params, config=config, mpu=mpu)
    return engine


def train_step(engine, step):
    # Every rank trains on the same batch, so any number of ranks computes the same update.
    torch.manual_seed(step)
    dtype = next(engine.module.parameters()).dtype
    engine.backward(engine(torch.randn(4, 33, dtype=dtype, device=engine.device)))
    engine.step()


def flip_a_bit(shard, element, bit):
    words = shard.view(torch.int16 if shard.element_size() == 2 else torch.int32)
    words[element] ^= 1 << bit


class TestAffineStateCheck(DistributedTest):
    world_size = 4
    reuse_dist_env = False

    @pytest.mark.parametrize('offload', [False, True])
    @pytest.mark.parametrize('stage', [1, 2, 3])
    def test_a_sound_engine_has_no_problems_and_the_defined_digests(self, stage, offload):
        zero_config = {'stage': stage}
        if offload:
            # On an accelerator the weights are there and the other states on the host.
            zero_config['offload_optimizer'] = {'device': 'cpu'}
        engine = engine_of(stage, zero_optimization=zero_config, zero_force_ds_cpu_optimizer=False)
        check = AffineStateCheck(engine)
        assert check.verify() == []
        train_step(engine, 0)
        train_step(engine, 1)

        assert check.verify() == []
        check.seal()
        assert check.changes() == []
        digests = check.digests()
        for name, param in engine.module.named_parameters():
            fp32 = safe_get_full_fp32_param(param).cpu()
            assert digests[name, 'weight'] == defined_digest(fp32.to(param.dtype))
            assert digests[name, 'fp32'] == defined_digest(fp32)
            for state in ('exp_avg', 'exp_avg_sq'):
                assert digests[name, state] == defined_digest(safe_get_full_optimizer_state(param, state).cpu())
        assert len(digests) == 4 * len(list(engine.module.parameters()))
        train_step(engine, 2)
        assert len(check.changes()) == len(digests)

    @pytest.mark.parametrize('stage', [0, 1, 3])
    def test_a_parameter_has_the_states_of_its_own_group(self, stage):

        def param_groups(model):
            # Adam keeps a third state per element only for the groups that ask for it.
            return [{
                'params': list(model.first.parameters()),
                'amsgrad': True
            }, {
                'params': list(model.last.parameters())
            }]

        engine = engine_of(stage, dtype=torch.float32, param_groups=param_groups)
        train_step(engine, 0)
        check = AffineStateCheck(engine)

        assert check.verify(seal=True) == []

        states = {}
        for name, state in check.digests():
            states.setdefault(name.split('.')[0], set()).add(state)
        master = {'fp32'} if stage else set()
        assert states['last'] == {'weight', 'exp_avg', 'exp_avg_sq'} | master
        assert states['first'] == states['last'] | {'max_exp_avg_sq'}

    @pytest.mark.skipif(get_accelerator().device_name() == 'cpu', reason='needs an accelerator beside the host')
    def test_states_of_a_partly_offloaded_optimizer_are_all_checked(self):
        if not deepspeed.ops.__compatible_ops__[CPUAdamBuilder.NAME]:
            pytest.skip('cpu-adam is not compatible')

        def param_groups(model):
            return [{'params': list(model.first.parameters())}, {'params': list(model.last.parameters())}]

        # Each group is a sub-group of its own: one is stepped on the device and one on the host, by two optimizers.
        zero_config = {'stage': 3, 'sub_group_size': 100, 'offload_optimizer': {'device': 'cpu', 'ratio': 0.5}}
        engine = engine_of(3,
                           param_groups=param_groups,
                           zero_optimization=zero_config,
                           optimizer={
                               'type': 'Adam',
                               'params': {
                                   'lr': 1e-2
                               }
                           })
        train_step(engine, 0)
        check = AffineStateCheck(engine)

        assert check.verify(seal=True) == []

        names = [name for name, _ in engine.module.named_parameters()]
        assert set(check.digests()) == {(name, state)
                                        for name in names
                                        for state in ('weight', 'fp32', 'exp_avg', 'exp_avg_sq')}
        assert {check._shard(name, 'exp_avg').device.type for name in names} == {'cpu', engine.device.type}

    @pytest.mark.parametrize('stage', [1, 3])
    @pytest.mark.parametrize('state', ['fp32', 'exp_avg', 'exp_avg_sq'])
    def test_a_flipped_bit_is_traced_to_its_rank_and_element(self, stage, state):
        engine = engine_of(stage)
        train_step(engine, 0)
        check = AffineStateCheck(engine)
        check.seal()
        param = engine.module.first.weight
        shard = zero_optimizer_storage_shard(param, None if state == 'fp32' else state)
        # The last rank with a part of the weight: a bit of the seventh element it holds.
        held = [None] * dist.get_world_size()
        dist.all_gather_object(held, shard.numel())
        damaged_rank = max(rank for rank, numel in enumerate(held) if numel > 6)
        starts = zero_optimizer_storage_affine_maps([param])[0].pieces_by_rank[damaged_rank]
        if dist.get_rank() == damaged_rank:
            flip_a_bit(shard, 6, 30)

        problem, = check.changes()

        assert (problem.param, problem.state, problem.ranks) == ('first.weight', state, (damaged_rank, ))
        row, column = problem.index
        assert row * 33 + column == starts[0].source_offset + 6

    @pytest.mark.skipif(not get_accelerator().is_fp16_supported(), reason='needs fp16')
    @pytest.mark.parametrize('stage', [1, 3])
    def test_steps_skipped_for_loss_scaling_are_no_damage(self, stage):
        fp16 = {'enabled': True, 'initial_scale_power': 24, 'hysteresis': 1}
        engine = engine_of(stage, dtype=torch.float16, fp16=fp16)
        check = AffineStateCheck(engine)
        for step in range(12):
            train_step(engine, step)
            assert check.verify() == []
        assert 0 < engine.skipped_steps < 12
        check.seal()
        assert check.changes() == []

    def test_copies_that_differ_name_the_odd_rank(self):
        engine = engine_of(1)
        train_step(engine, 0)
        check = AffineStateCheck(engine)
        if dist.get_rank() == 2:
            flip_a_bit(engine.module.last.weight.data.view(-1), 3, 7)

        problem, = check.verify()

        assert (problem.param, problem.state, problem.ranks) == ('last.weight', 'weight', (2, ))
        # Element 3 of a 3 x 17 weight.
        assert problem.index == (0, 3)

    def test_a_master_copy_that_the_weight_does_not_follow_is_found(self):
        engine = engine_of(3)
        train_step(engine, 0)
        check = AffineStateCheck(engine)
        assert check.verify() == []
        if dist.get_rank() == 1:
            flip_a_bit(zero_optimizer_storage_shard(engine.module.last.weight), 0, 30)

        problem, = check.verify()

        assert (problem.param, problem.state, problem.ranks) == ('last.weight', 'weight', (1, ))
        assert 'master copy' in problem.reason

    def test_verify_can_seal_what_it_has_digested(self):
        engine = engine_of(3)
        train_step(engine, 0)
        check = AffineStateCheck(engine)
        assert check.verify(seal=True) == []
        assert check.changes() == []
        train_step(engine, 1)
        assert check.verify() == []
        assert check.changes(), 'verify() alone must leave the sealed state as it was'
        assert check.verify(seal=True) == []
        if dist.get_rank() == 1:
            flip_a_bit(zero_optimizer_storage_shard(engine.module.last.weight, 'exp_avg'), 0, 30)

        problem, = check.changes()

        assert (problem.param, problem.state, problem.ranks) == ('last.weight', 'exp_avg', (1, ))

    @pytest.mark.parametrize('stage', [1, 3])
    def test_a_part_of_the_state_can_be_checked_at_a_time(self, stage):
        engine = engine_of(stage)
        train_step(engine, 0)
        check = AffineStateCheck(engine)
        parts = [['first.weight', 'last.bias'], ['first.bias', 'last.weight']]
        whole = check.digests()
        for part in parts:
            assert check.digests(part) == {key: digest for key, digest in whole.items() if key[0] in part}

        # The other part was sealed before the last step, and what it was then must not count any more.
        for step in range(1, 5):
            assert check.verify(parts[step % 2], seal=True) == []
            assert check.changes() == []
            train_step(engine, step)

        check.seal(parts[0])
        # Rank 3 holds a part of it under both stages.
        if dist.get_rank() == 3:
            flip_a_bit(zero_optimizer_storage_shard(engine.module.last.weight), 0, 30)
        assert check.changes() == []
        assert check.verify(parts[0]) == []
        problem, = check.verify(parts[1])
        assert problem.param == 'last.weight'

    def test_a_check_of_a_part_reads_no_other_state(self):
        engine = engine_of(3)
        train_step(engine, 0)
        check = AffineStateCheck(engine)
        names = {param: name for name, param in engine.module.named_parameters()}
        read = set()

        def recorded_shard(param, optim_state_key=None):
            read.add(names[param])
            return zero_optimizer_storage_shard(param, optim_state_key)

        affine_state_check.zero_optimizer_storage_shard = recorded_shard
        try:
            for check_part in (check.digests, check.seal, check.verify, lambda params: check.changes()):
                read.clear()
                check_part(['first.bias', 'last.weight'])
                assert read == {'first.bias', 'last.weight'}
        finally:
            affine_state_check.zero_optimizer_storage_shard = zero_optimizer_storage_shard

    def test_a_parameter_the_engine_does_not_have_is_refused(self):
        check = AffineStateCheck(engine_of(1))
        for method in (check.digests, check.verify, check.seal):
            with pytest.raises(ValueError, match='first.wieght'):
                method(['first.weight', 'first.wieght'])

    def test_copies_that_differed_when_they_were_sealed_are_still_reported(self):
        engine = engine_of(1)
        train_step(engine, 0)
        check = AffineStateCheck(engine)
        if dist.get_rank() == 2:
            flip_a_bit(engine.module.last.weight.data.view(-1), 3, 7)
        check.seal(['first.weight'])
        assert check.changes() == []
        check.seal(['last.weight'])

        problem, = check.changes()

        assert (problem.param, problem.state, problem.ranks) == ('last.weight', 'weight', (2, ))

    def test_a_move_to_other_ranks_keeps_the_digests(self):
        # The engine lives on ranks 1 and 2 for a while, and only they check it.
        everyone, pair = TrainerMPU([0, 1, 2, 3]), TrainerMPU([1, 2])
        engine = engine_of(3, mpu=everyone, train_batch_size=4)
        train_step(engine, 0)
        before = AffineStateCheck(engine).digests()

        Zero3Repartition(engine, pair).execute()

        if dist.get_rank() in (1, 2):
            check = AffineStateCheck(engine, group=pair.get_data_parallel_group())
            assert check.changes(since=before) == []
            assert check.digests() == before
            shard = zero_optimizer_storage_shard(engine.module.first.weight, 'exp_avg')
            if dist.get_rank() == 2:
                flip_a_bit(shard, 0, 30)
            problem, = check.changes(since=before)
            assert (problem.param, problem.state, problem.ranks) == ('first.weight', 'exp_avg', (2, ))

    def test_an_engine_on_some_of_the_ranks_names_them_by_their_global_rank(self):
        some = TrainerMPU([1, 2, 3])
        if dist.get_rank() == 0:
            return
        engine = engine_of(1, mpu=some)
        train_step(engine, 0)
        check = AffineStateCheck(engine, group=some.get_data_parallel_group())
        assert check.verify() == []
        if dist.get_rank() == 3:
            flip_a_bit(engine.module.last.weight.data.view(-1), 3, 7)

        problem, = check.verify()

        assert (problem.param, problem.state, problem.ranks) == ('last.weight', 'weight', (3, ))

    def test_an_engine_without_an_optimizer_has_its_weights_checked(self):
        torch.manual_seed(0)
        engine, *_ = deepspeed.initialize(model=TwoLayers(), config={'train_micro_batch_size_per_gpu': 1})
        check = AffineStateCheck(engine)
        assert check.verify() == []
        assert set(check.digests()) == {(name, 'weight') for name, _ in engine.module.named_parameters()}
        if dist.get_rank() == 2:
            flip_a_bit(engine.module.first.bias.data, 4, 30)

        problem, = check.verify()

        assert (problem.param, problem.ranks, problem.index) == ('first.bias', (2, ), (4, ))

    def test_an_inf_that_one_rank_applies_is_found_without_zero(self):
        engine = engine_of(0, dtype=torch.float32)
        train_step(engine, 0)
        check = AffineStateCheck(engine)
        assert check.verify() == []
        if dist.get_rank() == 2:
            engine.optimizer.state[engine.module.first.bias]['exp_avg'][4] = float('inf')

        problem, = check.verify()

        assert (problem.param, problem.state, problem.ranks) == ('first.bias', 'exp_avg', (2, ))

    @pytest.mark.parametrize('stages', [(1, 3), (3, 2)])
    def test_the_digests_carry_over_to_another_zero_stage(self, stages):
        digests = []
        for stage in stages:
            # The weights before any step: every stage starts from the same ones.
            digests.append(AffineStateCheck(engine_of(stage)).digests())

        assert digests[0] == digests[1]

    @pytest.mark.parametrize('stage', [1, 3])
    def test_a_tensor_parallel_engine_has_the_digests_of_the_whole_model(self, stage):
        whole = {name: param.detach().to(torch.bfloat16) for name, param in engine_of(1).module.named_parameters()}
        check = AffineStateCheck(engine_of(stage, tensor_parallel=TWO_TENSOR_PARALLEL_RANKS))

        assert check.verify() == []
        digests = check.digests()
        for name, param in whole.items():
            assert digests[name, 'weight'] == defined_digest(param)

    @pytest.mark.parametrize('stage', [1, 3])
    @pytest.mark.parametrize('layer', ['first', 'last'])
    def test_a_flipped_bit_is_traced_under_tensor_parallelism(self, stage, layer):
        engine = engine_of(stage, tensor_parallel=TWO_TENSOR_PARALLEL_RANKS)
        train_step(engine, 0)
        check = AffineStateCheck(engine)
        check.seal()
        # The bias of the first layer is split over the tensor-parallel ranks. That of the last has a copy on both, and
        # two copies alone don't tell which of them is the odd one.
        bias = getattr(engine.module, layer).bias
        shard = zero_optimizer_storage_shard(bias, 'exp_avg')
        held = [None] * dist.get_world_size()
        dist.all_gather_object(held, shard.numel())
        damaged_rank = max(rank for rank in (1, 3) if held[rank] > 0)
        before = safe_get_full_optimizer_state(bias, 'exp_avg').clone()
        if dist.get_rank() == damaged_rank:
            flip_a_bit(shard, 0, 30)
        after = safe_get_full_optimizer_state(bias, 'exp_avg')

        problem, = check.changes()

        assert (problem.param, problem.state, problem.ranks) == (f'{layer}.bias', 'exp_avg', (damaged_rank, ))
        # Ranks 1 and 3 have the second half of a split bias.
        sizes = [None] * dist.get_world_size()
        dist.all_gather_object(sizes, before.numel())
        if dist.get_rank() in (1, 3):
            element, = (before != after).nonzero().view(-1).tolist()
            assert problem.index == (element + (sizes[0] if layer == 'first' else 0), )

    def test_host_copies_from_an_offload_are_not_states(self):
        engine = engine_of(3)
        train_step(engine, 0)
        check = AffineStateCheck(engine)
        check.seal()
        before = check.digests()

        offload_adam_states(engine.optimizer.optimizer, 'cpu')
        assert check.changes() == []
        reload_adam_states(engine.optimizer.optimizer, engine.device)

        # ZeRO-3 keeps the host copies for the next offload, and they go stale at the next step.
        assert check.digests() == before
        train_step(engine, 1)
        assert set(check.digests()) == set(before)

    def test_experts_of_a_moe_layer_are_refused(self):
        experts = MoE(hidden_size=4, expert=torch.nn.Linear(4, 4), num_experts=4, ep_size=4, k=1)
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), experts)
        engine = SimpleNamespace(module=model,
                                 pipeline_parallelism=False,
                                 zenflow=False,
                                 super_offload=lambda: False,
                                 _config=SimpleNamespace(zero_config=SimpleNamespace(reflow=None)))
        with pytest.raises(NotImplementedError, match='different experts'):
            AffineStateCheck(engine)


def test_an_optimizer_that_steps_in_the_background_is_refused():
    engine = SimpleNamespace(module=TwoLayers(), pipeline_parallelism=False, zenflow=True)
    with pytest.raises(NotImplementedError, match='in the background'):
        AffineStateCheck(engine)


def test_a_pipeline_engine_is_refused():
    # Its ranks hold different parameters, so they would wait for each other in all-reduces of different sizes.
    engine = SimpleNamespace(module=TwoLayers(), pipeline_parallelism=True)
    with pytest.raises(NotImplementedError, match='pipeline'):
        AffineStateCheck(engine)


def test_autoep_experts_are_refused():
    experts = AutoEPMoELayer.__new__(AutoEPMoELayer)
    torch.nn.Module.__init__(experts)
    engine = SimpleNamespace(module=torch.nn.Sequential(torch.nn.Linear(4, 4), experts),
                             pipeline_parallelism=False,
                             zenflow=False,
                             super_offload=lambda: False,
                             _config=SimpleNamespace(zero_config=SimpleNamespace(reflow=None)))
    with pytest.raises(NotImplementedError, match='AutoEP'):
        AffineStateCheck(engine)
