# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Tests for the colocated vLLM rollout backend.

Most tests replace vLLM with a fake that records the calls the backend makes,
so the layout of the returned batch, the weight-sync handshake and the memory
hand-over order are checked without GPUs or vLLM installed. Gathering ZeRO-3
partitions needs GPUs, and ``TestColocatedVLLM`` needs vLLM and a GPU.
"""

import importlib.util
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from unit.common import DistributedTest
from deepspeed.runtime.rollout import (ResponseTokenBatch, RolloutRequest, SamplingConfig, VLLMRollout,
                                       VLLMRolloutConfig, build_rollout, shifted_rollout_log_probs, token_log_probs)
from deepspeed.runtime.rollout.vllm_rollout import iter_weight_chunks, plan_weight_chunks
from deepspeed.runtime.rollout.vllm_weight_transfer import MAILBOX, WeightMailbox, load_from_mailbox

PAD = 0
EOS = 2


class FakeTokenizer:
    pad_token_id = PAD
    eos_token_id = EOS


class FakeVLLMModel:

    def __init__(self):
        self.loaded = []

    def load_weights(self, weights):
        self.loaded.extend(name for name, _ in weights)


class FakeLLM:
    """Stands in for ``vllm.LLM`` in external-launcher mode (one local worker)."""

    def __init__(self, log, responses, **kwargs):
        self.kwargs = kwargs
        self.log = log
        self.responses = responses
        self.model = FakeVLLMModel()
        self.update_calls = 0
        self.prompts = None
        self.sampling_params = None
        log.append("llm_init")
        # Like vLLM, which seeds the global RNGs and lowers torch's CPU thread count while it builds.
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.set_num_threads(1)

    def sleep(self, level=1):
        self.log.append(f"sleep{level}")

    def wake_up(self, tags=None):
        self.log.append(f"wake:{','.join(tags) if tags else 'all'}")

    def reset_prefix_cache(self):
        self.log.append("reset_prefix_cache")

    def collective_rpc(self, method, args=(), kwargs=None, timeout=None):
        self.log.append(method)
        if method == "update_weights":
            self.update_calls += 1
            load_from_mailbox(self.model, args[0]["token"])
        return [None]

    def generate(self, prompts, sampling_params, use_tqdm=True):
        self.prompts = prompts
        self.sampling_params = sampling_params
        outputs = []
        per_prompt = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(prompts)
        for i, _ in enumerate(prompts):
            completions = []
            for j in range(per_prompt[i].n):
                tokens = self.responses[(i, j)]
                logprobs = [{tok: SimpleNamespace(logprob=-(k + 1) / 10.0)} for k, tok in enumerate(tokens)]
                routed = torch.full((len(prompts[i]["prompt_token_ids"]) + len(tokens) - 1, 2, 2), i * 10 + j)
                completions.append(SimpleNamespace(index=j, token_ids=tokens, logprobs=logprobs,
                                                   routed_experts=routed))
            # vLLM does not promise completion order; the backend sorts by index.
            outputs.append(SimpleNamespace(outputs=list(reversed(completions))))
        return outputs


class FakeEngine:

    def __init__(self, log, module, stage=2):
        self.log = log
        self.module = module
        self.optimizer = object()
        self._stage = stage

    def zero_optimization_stage(self):
        return self._stage

    def offload_states(self, include=None, **kwargs):
        self.log.append("offload_states")
        self.offloaded = list(include)

    def reload_states(self, **kwargs):
        self.log.append("reload_states")


class TinyPolicy(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(8, 4)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(3)])
        self.norm = torch.nn.LayerNorm(4)


def make_rollout(responses=None, cfg=None, stage=2, policy=None):
    log = []
    llms = []

    def llm_factory(**kwargs):
        llm = FakeLLM(log, responses or {}, **kwargs)
        llms.append(llm)
        return llm

    api = SimpleNamespace(LLM=llm_factory,
                          SamplingParams=lambda **kw: SimpleNamespace(**kw),
                          TokensPrompt=lambda **kw: dict(kw))
    engine = FakeEngine(log, TinyPolicy() if policy is None else policy, stage=stage)
    rollout = VLLMRollout(engine, FakeTokenizer(), cfg or VLLMRolloutConfig(model="tiny"), vllm_api=api)
    return rollout, llms[0], engine, log


def test_construction_makes_room_then_sleeps():
    rollout, llm, engine, log = make_rollout()
    assert log == ["offload_states", "llm_init", "sleep2", "reload_states"]
    assert llm.kwargs["distributed_executor_backend"] == "external_launcher"
    assert llm.kwargs["weight_transfer_config"] == {"backend": "deepspeed_local"}
    assert llm.kwargs["enable_sleep_mode"] is True
    assert llm.kwargs["load_format"] == "dummy"
    assert llm.kwargs["logprobs_mode"] == "processed_logprobs"
    assert "data_parallel_size" not in llm.kwargs
    # lp params stay on the GPU: the weight sync reads them.
    assert "lp_params" not in [str(s.value) for s in engine.offloaded]


def test_construction_keeps_the_trainer_rng_and_threads():

    def draws():
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    def seed_all():
        random.seed(123)
        np.random.seed(123)
        torch.manual_seed(123)

    policy = TinyPolicy()  # its initialization draws from torch's RNG
    seed_all()
    expected = draws()
    seed_all()
    num_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        make_rollout(policy=policy)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(num_threads)
    assert draws() == expected


def test_construction_keeps_trainer_modules_callable(monkeypatch):

    class Decoder(torch.nn.Module):

        def forward(self, x):
            return x + 1

    fake_llm_init = FakeLLM.__init__

    def init_replacing_call(self, *args, **kwargs):
        fake_llm_init(self, *args, **kwargs)
        # As vLLM's Transformers backend does: the new __call__ needs state only the instances it compiles have.
        self.decoder = Decoder()
        self.decoder.do_not_compile = False
        self.decoder.compiled = lambda x: x + 2
        Decoder.__call__ = lambda module, x: module.compiled(x)

    monkeypatch.setattr(FakeLLM, "__init__", init_replacing_call)
    hook_outputs = []

    def record(module, args, output):
        hook_outputs.append(output.item())

    policy = TinyPolicy()
    policy.decoder = Decoder()
    policy.decoder.register_forward_hook(record)
    _, llm, _, _ = make_rollout(policy=policy)
    later_decoder = Decoder()
    later_decoder.register_forward_hook(record)
    assert policy.decoder(torch.zeros(1)).item() == 1
    assert later_decoder(torch.zeros(1)).item() == 1
    assert hook_outputs == [1, 1]
    assert llm.decoder(torch.zeros(1)).item() == 2


def test_requires_model_path():
    with pytest.raises(ValueError, match="model"):
        VLLMRollout(None, FakeTokenizer(), VLLMRolloutConfig(), vllm_api=SimpleNamespace())


def test_rejects_expandable_segments(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with pytest.raises(ValueError, match="expandable_segments"):
        make_rollout()


def test_sync_then_release_order_and_weights():
    rollout, llm, engine, log = make_rollout()
    log.clear()
    rollout.sync_weights(step=3)
    assert log[:3] == ["offload_states", "wake:weights", "start_weight_update"]
    assert log[-3:] == ["finish_weight_update", "wake:kv_cache,scheduling", "reset_prefix_cache"]
    expected = [name for name, _ in engine.module.named_parameters()]
    assert llm.model.loaded == expected
    assert len(MAILBOX) == 0
    assert rollout.weight_version == 3

    log.clear()
    rollout.release()
    assert log == ["sleep2", "reload_states"]


def test_generate_before_sync_raises():
    rollout, *_ = make_rollout()
    request = RolloutRequest(prompt_ids=torch.tensor([[5, 6]]), prompt_attention_mask=torch.ones(1, 2))
    with pytest.raises(RuntimeError, match="sync_weights"):
        rollout.generate(request, SamplingConfig(max_new_tokens=4))


def test_generate_layout_logprobs_and_routes():
    responses = {
        (0, 0): [7, EOS],
        (0, 1): [7, 7, 7],
        (1, 0): [EOS],
        (1, 1): [4, 5, EOS],
    }
    cfg = VLLMRolloutConfig(model="tiny", return_routed_experts=True)
    policy = TinyPolicy()
    policy.generation_config = SimpleNamespace(eos_token_id=[EOS, 9])
    rollout, llm, _, _ = make_rollout(responses, cfg, policy=policy)
    prompt_ids = torch.tensor([[0, 0, 5, 6], [3, 4, 5, 6]])
    prompt_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    with rollout.rollout_phase(step=0):
        batch = rollout.generate(RolloutRequest(prompt_ids, prompt_mask),
                                 SamplingConfig(max_new_tokens=3, n_samples_per_prompt=2, temperature=0.7))

    # Left padding is stripped before the prompts reach vLLM.
    assert llm.prompts[0]["prompt_token_ids"] == [5, 6]
    assert llm.prompts[1]["prompt_token_ids"] == [3, 4, 5, 6]
    assert llm.sampling_params.n == 2 and llm.sampling_params.logprobs == 0
    assert llm.sampling_params.top_k == 0 and llm.sampling_params.detokenize is False
    assert llm.sampling_params.stop_token_ids == [EOS, 9]

    assert batch.input_ids.tolist() == [
        [0, 0, 5, 6, 7, EOS, PAD],
        [0, 0, 5, 6, 7, 7, 7],
        [3, 4, 5, 6, EOS, PAD, PAD],
        [3, 4, 5, 6, 4, 5, EOS],
    ]
    assert batch.attention_mask.tolist() == [
        [0, 0, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 1],
    ]
    assert batch.response_start_idx.tolist() == [4, 4, 4, 4]
    assert batch.rollout_log_probs[1, 4:].tolist() == pytest.approx([-0.1, -0.2, -0.3])
    assert batch.rollout_log_probs[:, :4].abs().sum() == 0

    # Shifted rollout logprobs line up with the response targets.
    targets = ResponseTokenBatch.from_rollout(batch)
    shifted = shifted_rollout_log_probs(batch)
    assert ((shifted != 0) == targets.response_mask).all()

    assert [int(r[0, 0, 0]) for r in batch.routed_experts] == [0, 1, 10, 11]
    assert batch.routed_experts[0].shape[0] == 2 + 2 - 1


def test_level_one_generate_without_sync_makes_room_first():
    cfg = VLLMRolloutConfig(model="tiny", sleep_level=1)
    rollout, _, _, log = make_rollout(responses={(0, 0): [3]}, cfg=cfg)
    rollout.sync_weights(0)
    rollout.release()
    log.clear()
    rollout.generate(RolloutRequest(torch.tensor([[5]]), torch.ones(1, 1, dtype=torch.long)),
                     SamplingConfig(max_new_tokens=2))
    assert log == ["offload_states", "wake:all"]


def test_greedy_sampling_and_static_width():
    responses = {(0, 0): [7]}
    cfg = VLLMRolloutConfig(model="tiny", pad_to_max_new_tokens=True, return_logprobs=False)
    rollout, llm, _, _ = make_rollout(responses, cfg)
    rollout.sync_weights(0)
    batch = rollout.generate(RolloutRequest(torch.tensor([[5]]), torch.ones(1, 1, dtype=torch.long)),
                             SamplingConfig(max_new_tokens=4, temperature=0.0, top_k=5, top_p=0.5))
    assert llm.sampling_params.temperature == 0.0
    assert llm.sampling_params.top_k == 0 and llm.sampling_params.top_p == 1.0
    assert not hasattr(llm.sampling_params, "logprobs")
    assert batch.input_ids.tolist() == [[5, 7, PAD, PAD, PAD]]
    assert batch.rollout_log_probs is None


def test_sleep_level_zero_never_sleeps_and_stage0_never_offloads():
    cfg = VLLMRolloutConfig(model="tiny", sleep_level=0)
    rollout, llm, _, log = make_rollout(cfg=cfg, stage=0)
    assert log == ["llm_init"]
    assert llm.kwargs["enable_sleep_mode"] is False
    log.clear()
    rollout.sync_weights(1)
    assert "wake:weights" not in log and "offload_states" not in log
    rollout.release()
    assert "sleep2" not in log


def _fake_world(monkeypatch, size, rank, peers=None):
    from deepspeed.runtime.rollout import vllm_rollout

    monkeypatch.setattr(vllm_rollout.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(vllm_rollout.dist, "get_world_size", lambda group=None: size)
    monkeypatch.setattr(vllm_rollout.dist, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(vllm_rollout.dist, "new_group", lambda ranks: tuple(ranks))

    def all_gather_object(object_list, obj, group=None):
        for i, member in enumerate(group):
            object_list[i] = obj if member == rank else peers[member]

    monkeypatch.setattr(vllm_rollout.dist, "all_gather_object", all_gather_object)


@pytest.mark.parametrize("engine_kwargs, expected", [({}, None), ({"enable_expert_parallel": True}, 4)])
def test_replicas_are_coupled_only_for_expert_parallelism(monkeypatch, engine_kwargs, expected):
    _fake_world(monkeypatch, size=4, rank=2)
    cfg = VLLMRolloutConfig(model="tiny", engine_kwargs=engine_kwargs)
    _, llm, _, _ = make_rollout(cfg=cfg)
    assert llm.kwargs.get("data_parallel_size") == expected
    assert llm.kwargs["seed"] == 2


def test_tensor_parallel_ranks_schedule_the_same_prompts(monkeypatch):
    # Rank 3 is the second rank of replica 1; its peer, rank 2, holds one prompt.
    _fake_world(monkeypatch, size=4, rank=3, peers={2: [[7, 7, 7]]})
    cfg = VLLMRolloutConfig(model="tiny", tensor_parallel_size=2)
    responses = {(0, 0): [3, EOS], (1, 0): [4, 4, EOS], (2, 0): [5]}
    rollout, llm, _, _ = make_rollout(responses=responses, cfg=cfg)
    assert rollout._replica_group == (2, 3)
    assert llm.kwargs["seed"] == 1
    rollout.sync_weights(0)
    request = RolloutRequest(prompt_ids=torch.tensor([[PAD, 5, 6], [5, 6, 7]]),
                             prompt_attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]))
    batch = rollout.generate(request, SamplingConfig(max_new_tokens=4))
    assert [p["prompt_token_ids"] for p in llm.prompts] == [[7, 7, 7], [5, 6], [5, 6, 7]]
    assert batch.input_ids.tolist() == [[PAD, 5, 6, 4, 4, EOS], [5, 6, 7, 5, PAD, PAD]]


def test_tensor_parallel_ranks_agree_on_sampling_seeds(monkeypatch):
    # Unseeded, vLLM would draw seeds from numpy's global RNG, which the trainer
    # may have advanced differently on each rank of a replica.
    cfg = VLLMRolloutConfig(model="tiny", tensor_parallel_size=2)
    request = RolloutRequest(torch.tensor([[5]]), torch.ones(1, 1, dtype=torch.long))
    seeds = {}
    for rank in (0, 1):
        _fake_world(monkeypatch, size=2, rank=rank, peers={0: [[5]], 1: [[5]]})
        rollout, llm, _, _ = make_rollout(responses={(0, 0): [3], (1, 0): [3]}, cfg=cfg)
        rollout.sync_weights(0)
        np.random.seed(rank)
        seeds[rank] = []
        for _ in range(2):
            rollout.generate(request, SamplingConfig(max_new_tokens=2))
            seeds[rank].extend(params.seed for params in llm.sampling_params)
    assert seeds[0] == seeds[1]
    # Different prompts and different calls sample independently.
    assert len(set(seeds[0])) == len(seeds[0])


@pytest.mark.parametrize("fused", [False, True])
def test_zero3_offloads_optimizer_states_only_for_fused_adam(monkeypatch, fused):
    from deepspeed.ops.adam.fused_adam import FusedAdam

    rollout, _, engine, _ = make_rollout(stage=2)
    engine._stage = 3
    inner = object.__new__(FusedAdam) if fused else torch.optim.SGD([torch.zeros(1)], lr=0.1)
    engine.optimizer = SimpleNamespace(optimizer=inner)
    names = {str(s.value) for s in rollout._offload_includes()}
    assert ("optim_states" in names) is fused
    assert ("hp_params" in names) is fused
    assert "lp_grads" in names and "lp_params" not in names


def test_plan_weight_chunks_keeps_layers_whole():
    layer = [(f"model.layers.{i}.{p}", torch.zeros(256)) for i in range(3) for p in ("q", "k", "v")]
    named = [("model.embed_tokens.weight", torch.zeros(512))] + layer + [("lm_head.weight", torch.zeros(512))]
    # Each layer is 3 KiB; a 4 KiB bucket fits one layer per chunk.
    chunks = plan_weight_chunks(named, bucket_bytes=4096)
    for chunk in chunks:
        keys = {name.split(".")[2] for name, _ in chunk if name.startswith("model.layers.")}
        assert len(keys) <= 1
    assert [name for chunk in chunks for name, _ in chunk] == [name for name, _ in named]
    with pytest.raises(ValueError):
        plan_weight_chunks(named, bucket_bytes=0)


def test_weights_are_pushed_in_checkpoint_layout(tmp_path):
    # vLLM loads checkpoint names; transformers 5 fuses MoE experts in memory.
    transformers = pytest.importorskip("transformers")
    from safetensors.torch import load_file

    config = transformers.Qwen3MoeConfig(vocab_size=64,
                                         hidden_size=16,
                                         intermediate_size=32,
                                         moe_intermediate_size=8,
                                         num_hidden_layers=2,
                                         num_attention_heads=2,
                                         num_key_value_heads=2,
                                         head_dim=8,
                                         num_experts=4,
                                         num_experts_per_tok=2)
    model = transformers.Qwen3MoeForCausalLM(config)
    model.save_pretrained(tmp_path)
    checkpoint = load_file(tmp_path / "model.safetensors")

    weights = dict(pair for chunk in iter_weight_chunks(model, bucket_bytes=1 << 10) for pair in chunk)
    assert weights.keys() == checkpoint.keys()
    for name, tensor in weights.items():
        assert torch.equal(tensor, checkpoint[name]), name


class TestZeRO3Weights(DistributedTest):
    world_size = 2

    def test_chunks_carry_the_full_weights(self):
        # Each rank holds only its partition; vLLM needs the whole tensors.
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Linear(16, 4))
        expected = {name: value.clone() for name, value in model.state_dict().items()}
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "AdamW"
            },
            "zero_optimization": {
                "stage": 3
            }
        }
        engine, _, _, _ = deepspeed.initialize(model=model, config=config, model_parameters=model.parameters())

        weights = {}
        for chunk in iter_weight_chunks(engine.module, bucket_bytes=1):
            weights.update((name, value.cpu()) for name, value in chunk)

        assert sorted(weights) == sorted(expected)
        for name, value in expected.items():
            torch.testing.assert_close(weights[name], value)


@pytest.mark.skipif(importlib.util.find_spec("vllm") is None or get_accelerator().device_name() != "cuda",
                    reason="needs vLLM and a GPU")
class TestColocatedVLLM(DistributedTest):
    world_size = 1

    def test_grpo_loop_samples_from_current_weights(self, tmpdir):
        from transformers import AutoModelForCausalLM, Qwen2Config

        model_config = Qwen2Config(vocab_size=1000,
                                   hidden_size=128,
                                   intermediate_size=256,
                                   num_hidden_layers=2,
                                   num_attention_heads=2,
                                   num_key_value_heads=2,
                                   max_position_embeddings=256,
                                   architectures=["Qwen2ForCausalLM"])  # else vLLM runs it as an embedding model
        model_config.save_pretrained(str(tmpdir))
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(model_config, dtype=torch.bfloat16)
        with torch.no_grad():
            model.lm_head.weight.mul_(8)  # a peaked distribution, so other weights give clearly other log-probs
        ds_config = {
            "train_micro_batch_size_per_gpu": 4,
            "bf16": {
                "enabled": True
            },
            "optimizer": {
                "type": "AdamW",
                "params": {
                    "lr": 0.05,
                    "torch_adam": True
                }
            },
            "zero_optimization": {
                "stage": 2
            }
        }
        engine, _, _, _ = deepspeed.initialize(model=model, config=ds_config, model_parameters=model.parameters())
        cfg = VLLMRolloutConfig(
            model=str(tmpdir),
            gpu_memory_utilization=0.2,
            max_model_len=128,
            max_num_seqs=4,
            # The backend where vLLM rewrites the Transformers class the trainer's model uses.
            engine_kwargs={
                "model_impl": "transformers",
                "skip_tokenizer_init": True
            })
        tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1)
        memory_fraction = torch.cuda.get_per_process_memory_fraction()  #ignore-cuda
        rollout = build_rollout(cfg, student_engine=engine, tokenizer=tokenizer)
        prompt_ids = torch.randint(10, 1000, (4, 8), generator=torch.Generator().manual_seed(0))
        request = RolloutRequest(prompt_ids=prompt_ids.to(engine.device),
                                 prompt_attention_mask=torch.ones_like(prompt_ids).to(engine.device))

        # The second rollout can only match if the sync picked up the optimizer step.
        for step in range(2):
            with rollout.rollout_phase(step):
                batch = rollout.generate(request, SamplingConfig(max_new_tokens=16))
            response = ResponseTokenBatch.from_rollout(batch)
            logits = engine(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits
            log_probs = token_log_probs(response.select_causal_logits(logits), response.target_ids)
            diff = (log_probs.detach() - shifted_rollout_log_probs(batch))[response.response_mask]
            assert diff.abs().mean() < 0.1
            engine.backward(-log_probs[response.response_mask].mean())
            engine.step()
        # The trainer may reserve as much device memory as before: vLLM must not cap this process.
        assert torch.cuda.get_per_process_memory_fraction() == memory_fraction  #ignore-cuda

        # Responses end at the EOS ids of the policy's generation config, as with the hybrid_engine rollout. The
        # tokens sampled above, which training just made likelier, serve as those ids.
        response_start = prompt_ids.shape[1]
        sampled = batch.input_ids[:, response_start:][batch.attention_mask[:, response_start:].bool()].unique()
        engine.module.generation_config.eos_token_id = sampled.tolist()
        with rollout.rollout_phase(2):
            batch = rollout.generate(request, SamplingConfig(max_new_tokens=16))
        response_mask = batch.attention_mask[:, response_start:].bool()
        ended = torch.isin(batch.input_ids[:, response_start:], sampled) & response_mask
        assert ended.any()
        assert not (ended[:, :-1] & response_mask[:, 1:]).any()  # nothing follows an EOS id

        free_before = get_accelerator().available_memory()
        rollout.shutdown()
        assert get_accelerator().available_memory() > free_before  # shutdown releases what vLLM held while asleep
        dist.barrier()  # releasing vLLM must leave the trainer's process groups usable


def test_mailbox_take_once():
    box = WeightMailbox()
    token = box.put([("w", torch.zeros(1))])
    model = FakeVLLMModel()
    assert load_from_mailbox(model, token, box) == 1
    assert model.loaded == ["w"]
    with pytest.raises(KeyError, match="external_launcher"):
        box.take(token)


def test_build_rollout_vllm_needs_engine():
    with pytest.raises(ValueError, match="vllm rollout needs"):
        build_rollout(VLLMRolloutConfig(model="tiny"))
