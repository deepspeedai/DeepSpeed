# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Colocated vLLM rollout backend.

Every DeepSpeed rank hosts one vLLM worker in its own process
(``distributed_executor_backend="external_launcher"``), on the GPU the rank
trains on. vLLM's world is the DeepSpeed world: ``tensor_parallel_size``
consecutive ranks form one replica, which generates for the prompts of all its
ranks and returns each rank its own. Replicas are independent unless
``engine_kwargs`` enables vLLM's expert parallelism.

One training step looks like::

    rollout.sync_weights(step)        # trainer states -> CPU, vLLM wakes, weights pushed
    batch = rollout.generate(request, sampling)
    rollout.release()                 # vLLM sleeps, trainer states back on GPU

or, equivalently, ``with rollout.rollout_phase(step): batch = rollout.generate(...)``.

Weights move in-process: ZeRO-3 parameters are gathered a few decoder layers at
a time and handed to the local vLLM worker through vLLM's weight transfer
handshake (``start_weight_update`` / ``update_weights`` /
``finish_weight_update``) with the ``deepspeed_local`` backend, so vLLM's
layerwise reload re-derives fused and quantized layers as it does for its own
backends.

The returned :class:`RolloutBatch` keeps the hybrid engine's layout (left-padded
prompts, right-padded responses, ``response_start_idx`` equal to the prompt
width) and adds ``rollout_log_probs`` aligned with ``input_ids`` and, for MoE
models with ``return_routed_experts``, the routed experts per sample.
"""

import inspect
import os
import random
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.rollout.base import (RolloutBatch, RolloutEngine, RolloutRequest, SamplingConfig,
                                            response_eos_token_ids)
from deepspeed.runtime.rollout.vllm_weight_transfer import MAILBOX, register_local_weight_transfer
from deepspeed.runtime.zero import GatheredParameters
from deepspeed.utils import logger

_WAKE_WEIGHTS = ["weights"]
_WAKE_REST = ["kv_cache", "scheduling"]


@dataclass
class VLLMRolloutConfig:
    """Configuration for :class:`VLLMRollout`.

    ``model`` is the Hugging Face model path or id vLLM reads its config and
    tokenizer from. With the default ``load_format="dummy"`` vLLM loads no
    checkpoint: the first ``sync_weights`` call supplies the weights.
    """
    engine: str = "vllm"
    model: Optional[str] = None
    tokenizer: Optional[str] = None
    tensor_parallel_size: int = 1
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.5
    max_model_len: Optional[int] = None
    max_num_seqs: Optional[int] = None
    max_num_batched_tokens: Optional[int] = None
    enforce_eager: bool = False
    load_format: str = "dummy"
    seed: int = 0
    # Engine sleep level between rollouts: 1 keeps the weights in CPU memory,
    # 2 drops them (the next sync rewrites them anyway); 0 never sleeps.
    sleep_level: int = 2
    # Offload optimizer states, fp32 master weights and gradient buffers to
    # CPU while vLLM holds the GPU. The bf16/fp16 parameters (or ZeRO-3
    # partitions) stay, because the weight sync reads them.
    offload_trainer_states: bool = True
    # "processed_logprobs" reports log-probabilities after temperature, top-k
    # and top-p, i.e. of the distribution the token was drawn from.
    logprobs_mode: str = "processed_logprobs"
    return_logprobs: bool = True
    return_routed_experts: bool = False
    # Bytes of gathered parameters handed to vLLM per update call. A decoder
    # layer is never split across calls.
    weight_sync_bucket_bytes: int = 1 << 30
    # Under ZeRO-3, hand vLLM private copies of the gathered parameters instead
    # of views of DeepSpeed's gather buffers.
    clone_gathered_params: bool = True
    # Pad every response to ``max_new_tokens`` columns instead of to the
    # longest response in the batch.
    pad_to_max_new_tokens: bool = False
    attention_backend: Optional[str] = None
    # Extra keyword arguments for ``vllm.LLM`` (e.g. enable_expert_parallel,
    # quantization, kv_cache_dtype, compilation_config).
    engine_kwargs: Dict[str, Any] = field(default_factory=dict)
    # Maps a parameter name (as save_pretrained writes it) to the name vLLM
    # loads; return None to skip it. Defaults to stripping wrapper prefixes.
    param_name_map: Optional[Callable[[str], Optional[str]]] = None


_WRAPPER_PREFIXES = ("module.", "_orig_mod.", "_fsdp_wrapped_module.", "_checkpoint_wrapped_module.")


def default_param_name_map(name: str) -> Optional[str]:
    """Strip the wrapper prefixes DeepSpeed, torch.compile and checkpointing add."""
    for prefix in _WRAPPER_PREFIXES:
        name = name.replace(prefix, "")
    return name


def _layer_key(name: str) -> Optional[str]:
    """``"model.layers.3"`` for ``"model.layers.3.mlp.up_proj.weight"``; None without an index."""
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part.isdigit():
            return ".".join(parts[:i + 1])
    return None


def _is_zero3_param(param) -> bool:
    return hasattr(param, "ds_id")


def _full_numel(param) -> int:
    return param.ds_numel if _is_zero3_param(param) else param.numel()


def plan_weight_chunks(named_params: List[Tuple[str, Any]], bucket_bytes: int) -> List[List[Tuple[str, Any]]]:
    """Group ``(name, param)`` pairs into chunks of about ``bucket_bytes``.

    Parameters of one decoder layer (same leading ``prefix.<index>``) always
    share a chunk, so vLLM's layerwise reload sees each layer complete within
    one update call. A layer larger than the bucket gets a chunk of its own.
    The order of ``named_params`` is kept, so every rank plans the same
    collectives.
    """
    if bucket_bytes <= 0:
        raise ValueError("weight_sync_bucket_bytes must be positive")
    groups: List[List[Tuple[str, Any]]] = []
    last_key = object()
    for name, param in named_params:
        key = _layer_key(name)
        if key is None or key != last_key or not groups:
            groups.append([])
        groups[-1].append((name, param))
        last_key = key

    chunks: List[List[Tuple[str, Any]]] = []
    current: List[Tuple[str, Any]] = []
    current_bytes = 0
    for group in groups:
        group_bytes = sum(_full_numel(p) * p.element_size() for _, p in group)
        if current and current_bytes + group_bytes > bucket_bytes:
            chunks.append(current)
            current, current_bytes = [], 0
        current.extend(group)
        current_bytes += group_bytes
    if current:
        chunks.append(current)
    return chunks


def _to_checkpoint_format(module: torch.nn.Module, weights: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """The names and shapes ``save_pretrained`` writes, which are what vLLM loads.

    transformers 5 keeps some weights fused in memory (MoE experts, for one);
    ``revert_weight_conversion`` splits them back as ``save_pretrained`` does.
    """
    try:
        from transformers import PreTrainedModel
        from transformers.core_model_loading import revert_weight_conversion
    except ImportError:  # transformers < 5 has no revert_weight_conversion
        return weights
    if not isinstance(module, PreTrainedModel):
        return weights
    return revert_weight_conversion(module, weights)


def iter_weight_chunks(module: torch.nn.Module,
                       bucket_bytes: int,
                       name_map: Callable[[str], Optional[str]] = default_param_name_map,
                       clone_gathered: bool = True) -> Iterator[List[Tuple[str, torch.Tensor]]]:
    """Yield the module's full weights as lists of ``(checkpoint_name, tensor)``.

    ZeRO-3 partitions are all-gathered one chunk at a time (a collective over
    the parameters' ZeRO group, so every rank must iterate). Parameters whose
    mapped name is None are gathered with their chunk but not yielded.
    Hugging Face models are converted to their checkpoint layout first.
    """
    named = list(module.named_parameters())
    for chunk in plan_weight_chunks(named, bucket_bytes):
        params = [p for _, p in chunk]
        zero3 = any(_is_zero3_param(p) for p in params)
        with GatheredParameters(params):  # a no-op unless ZeRO-3 partitioned them
            weights = {}
            for name, param in chunk:
                tensor = param.data.detach()
                if zero3 and clone_gathered:
                    tensor = tensor.clone()
                weights[name] = tensor
            weights = _to_checkpoint_format(module, weights)
            mapped = [(name_map(name), tensor) for name, tensor in weights.items()]
            yield [(target, tensor) for target, tensor in mapped if target is not None]


@contextmanager
def _preserved_trainer_state():
    """While it builds, vLLM reseeds python, numpy, torch and the device, sets float32 matmul precision and
    lowers torch's CPU thread count; keep the trainer's."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    device_state = get_accelerator().get_rng_state()
    matmul_precision = torch.get_float32_matmul_precision()
    num_threads = torch.get_num_threads()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        get_accelerator().set_rng_state(device_state)
        torch.set_float32_matmul_precision(matmul_precision)
        torch.set_num_threads(num_threads)


@contextmanager
def _torch_num_threads(num_threads: int):
    previous = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@contextmanager
def _preserved_trainer_calls(module: torch.nn.Module):
    """vLLM's Transformers backend compiles a model by replacing ``__call__`` on the Transformers class, which also
    changes the trainer's modules of that class: ones built later skip their hooks, and before
    vllm-project/vllm#67686 the existing ones raise AttributeError. Only the instances vLLM compiles get the new
    ``__call__``.
    """
    trainer_calls = {type(child): type(child).__call__ for child in module.modules()}
    try:
        yield
    finally:
        for cls, trainer_call in trainer_calls.items():
            if cls.__call__ is not trainer_call:
                cls.__call__ = _call_if_compiled(cls.__call__, trainer_call)


def _call_if_compiled(vllm_call, trainer_call):

    def __call__(self, *args, **kwargs):
        # vLLM's replacement __init__ sets do_not_compile, False only on the instances it compiles.
        call = trainer_call if getattr(self, "do_not_compile", True) else vllm_call
        return call(self, *args, **kwargs)

    return __call__


def _import_vllm():
    from vllm import LLM, SamplingParams
    from vllm.distributed import parallel_state
    from vllm.inputs import TokensPrompt

    # The trainer owns the process groups in this process, but releasing vLLM's in-process engine ends in
    # destroy_distributed_environment(), which destroys every process group, the trainer's default one included.
    parallel_state.destroy_distributed_environment = lambda: None

    return SimpleNamespace(LLM=LLM, SamplingParams=SamplingParams, TokensPrompt=TokensPrompt)


class VLLMRollout(RolloutEngine):
    """Rollout engine backed by a vLLM worker colocated in every DeepSpeed rank.

    Args:
        engine: DeepSpeed engine wrapping the policy. Its module supplies the
            weights; its ``offload_states`` / ``reload_states`` make room for
            vLLM while it generates.
        tokenizer: Hugging Face tokenizer (``pad_token_id`` or ``eos_token_id``).
        cfg: :class:`VLLMRolloutConfig`.
        vllm_api: Optional namespace with ``LLM``, ``SamplingParams`` and
            ``TokensPrompt`` replacing vLLM's (tests).
    """

    name = "vllm"

    def __init__(self, engine, tokenizer, cfg: Optional[VLLMRolloutConfig] = None, vllm_api=None):
        self.engine = engine
        self.tokenizer = tokenizer
        self.cfg = cfg if cfg is not None else VLLMRolloutConfig()
        if not self.cfg.model:
            raise ValueError("VLLMRolloutConfig.model must name the Hugging Face model vLLM reads its config from")
        if self.cfg.sleep_level not in (0, 1, 2):
            raise ValueError("sleep_level must be 0, 1 or 2")
        self.name_map = self.cfg.param_name_map or default_param_name_map
        self._vllm = vllm_api if vllm_api is not None else _import_vllm()
        self._warned_continuous = False

        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        tp = self.cfg.tensor_parallel_size
        if tp < 1 or self.world_size % tp != 0:
            raise ValueError(f"tensor_parallel_size={tp} must divide the DeepSpeed world size {self.world_size}")
        self.data_parallel_size = self.world_size // tp
        self.data_parallel_rank = self.rank // tp
        self.tensor_parallel_rank = self.rank % tp

        self._check_environment()
        backend = register_local_weight_transfer() if vllm_api is None else "deepspeed_local"

        self._trainer_offloaded = False
        self._sleeping_level = 0
        self._weights_valid = self.cfg.load_format != "dummy"
        self.weight_version: Optional[int] = None
        self._generate_calls = 0

        self._replica_group = self._new_replica_group() if tp > 1 and dist.is_initialized() else None

        # vLLM sizes its KV cache from the memory free at start-up, so make
        # room before it profiles and give it back afterwards.
        self._offload_trainer()
        with _preserved_trainer_state(), _preserved_trainer_calls(engine.module):
            self.llm = self._vllm.LLM(**self._llm_kwargs(backend))
            # vLLM lowers torch's CPU thread count for its engine loop; generate() runs with that count.
            self._vllm_num_threads = torch.get_num_threads()
        self.sleep()
        self._reload_trainer()

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def _check_environment(self) -> None:
        alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        if self.cfg.sleep_level and "expandable_segments:True" in alloc_conf.replace(" ", ""):
            raise ValueError("vLLM sleep mode does not work with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; "
                             "unset it or set sleep_level=0")

    def _new_replica_group(self):
        """Process group of this replica's ranks (collective over the world)."""
        tp = self.cfg.tensor_parallel_size
        own = None
        for replica in range(self.data_parallel_size):
            group = dist.new_group(list(range(replica * tp, (replica + 1) * tp)))
            if replica == self.data_parallel_rank:
                own = group
        return own

    def _llm_kwargs(self, backend: str) -> Dict[str, Any]:
        cfg = self.cfg
        kwargs: Dict[str, Any] = dict(
            model=cfg.model,
            tokenizer=cfg.tokenizer or cfg.model,
            tensor_parallel_size=cfg.tensor_parallel_size,
            distributed_executor_backend="external_launcher",
            dtype=cfg.dtype,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            enforce_eager=cfg.enforce_eager,
            load_format=cfg.load_format,
            # Same seed inside a replica (its TP ranks must sample alike),
            # different seeds across replicas.
            seed=cfg.seed + self.data_parallel_rank,
            enable_sleep_mode=cfg.sleep_level > 0,
            weight_transfer_config={"backend": backend},
            logprobs_mode=cfg.logprobs_mode,
        )
        # Without data_parallel_size vLLM treats the replicas as independent.
        # Setting it makes them step in lockstep, which only expert parallelism
        # needs.
        if self.data_parallel_size > 1 and cfg.engine_kwargs.get("enable_expert_parallel"):
            kwargs["data_parallel_size"] = self.data_parallel_size
        for name in ("max_model_len", "max_num_seqs", "max_num_batched_tokens", "attention_backend"):
            value = getattr(cfg, name)
            if value is not None:
                kwargs[name] = value
        if cfg.return_routed_experts:
            kwargs["enable_return_routed_experts"] = True
        # vLLM's extensible KV cache caps what torch may reserve in this process, and keeps the cap while vLLM
        # sleeps, so it would limit the trainer too.
        if "enable_extensible_kv_cache" in inspect.signature(self._vllm.LLM).parameters:
            kwargs["enable_extensible_kv_cache"] = False
        kwargs.update(cfg.engine_kwargs)
        return kwargs

    # ------------------------------------------------------------------
    # memory hand-over between trainer and vLLM
    # ------------------------------------------------------------------

    def _trainer_can_offload(self) -> bool:
        if not self.cfg.offload_trainer_states or self.engine is None:
            return False
        if not hasattr(self.engine, "offload_states"):
            return False
        stage = getattr(self.engine, "zero_optimization_stage", lambda: 0)()
        return stage > 0 and getattr(self.engine, "optimizer", None) is not None

    def _offload_includes(self) -> list:
        from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum

        # Keep lp_params: the weight sync reads them (or gathers them).
        include = [
            OffloadStateTypeEnum.optim_states,
            OffloadStateTypeEnum.hp_params,
            OffloadStateTypeEnum.lp_grads,
            OffloadStateTypeEnum.contiguous_grad_buffer,
        ]
        if self.engine.zero_optimization_stage() == 3:
            from deepspeed.ops.adam.fused_adam import FusedAdam

            inner = getattr(self.engine.optimizer, "optimizer", None)
            if type(inner) is not FusedAdam:
                # ZeRO-3 can only move optimizer states and fp32 masters for FusedAdam.
                logger.warning_once("VLLMRollout: keeping optimizer states and fp32 weights on the GPU; ZeRO-3 "
                                    "offloads them only for DeepSpeed FusedAdam")
                include = include[2:]
        return include

    def _offload_trainer(self) -> None:
        if self._trainer_offloaded or not self._trainer_can_offload():
            return
        self.engine.offload_states(include=self._offload_includes())
        get_accelerator().empty_cache()
        self._trainer_offloaded = True

    def _reload_trainer(self) -> None:
        if not self._trainer_offloaded:
            return
        self.engine.reload_states()
        self._trainer_offloaded = False

    def sleep(self) -> None:
        """Put vLLM to sleep (no-op with ``sleep_level=0`` or when asleep)."""
        if self.cfg.sleep_level == 0 or self._sleeping_level:
            return
        self.llm.sleep(level=self.cfg.sleep_level)
        self._sleeping_level = self.cfg.sleep_level
        if self.cfg.sleep_level == 2:
            self._weights_valid = False

    def _wake(self, tags: List[str]) -> None:
        self.llm.wake_up(tags=tags)

    def release(self) -> None:
        """End a rollout phase: vLLM sleeps, trainer states return to the GPU."""
        self.sleep()
        get_accelerator().empty_cache()
        self._reload_trainer()

    @contextmanager
    def rollout_phase(self, step: int):
        """Sync weights for ``step``, yield for generation, then :meth:`release`."""
        self.sync_weights(step)
        try:
            yield self
        finally:
            self.release()

    # ------------------------------------------------------------------
    # weight sync
    # ------------------------------------------------------------------

    def _weight_source(self) -> torch.nn.Module:
        module = getattr(self.engine, "module", None)
        if module is None:
            raise ValueError("VLLMRollout needs a DeepSpeed engine (or an object with .module) to sync weights from")
        return module

    def sync_weights(self, step: int) -> None:
        """Push the trainer's current weights into vLLM and leave it ready to generate."""
        # A push that fails midway leaves vLLM with a mix of old and new weights, so they count only once it is done.
        self._weights_valid = False
        self._offload_trainer()
        if self._sleeping_level:
            self._wake(_WAKE_WEIGHTS)
        self._push_weights(self._weight_source())
        if self._sleeping_level:
            self._wake(_WAKE_REST)
            self._sleeping_level = 0
        self.llm.reset_prefix_cache()
        self._weights_valid = True
        self.weight_version = step

    def _push_weights(self, module: torch.nn.Module) -> None:
        self.llm.collective_rpc("start_weight_update")
        token = None
        try:
            for weights in iter_weight_chunks(module, self.cfg.weight_sync_bucket_bytes, self.name_map,
                                              self.cfg.clone_gathered_params):
                token = MAILBOX.put(weights)
                self.llm.collective_rpc("update_weights", args=({"token": token}, ))
                token = None
        finally:
            if token is not None:
                MAILBOX.discard(token)
        self.llm.collective_rpc("finish_weight_update")
        get_accelerator().synchronize()

    # ------------------------------------------------------------------
    # generation
    # ------------------------------------------------------------------

    def _pad_token_id(self) -> int:
        pad = getattr(self.tokenizer, "pad_token_id", None)
        if pad is None:
            pad = getattr(self.tokenizer, "eos_token_id", None)
        if pad is None:
            raise ValueError("The tokenizer must define pad_token_id or eos_token_id")
        return int(pad)

    def _sampling_params(self, sampling: SamplingConfig, seed: Optional[int] = None):
        greedy = sampling.temperature <= 0.0
        kwargs = dict(
            n=sampling.n_samples_per_prompt,
            max_tokens=sampling.max_new_tokens,
            temperature=0.0 if greedy else sampling.temperature,
            top_p=1.0 if greedy else sampling.top_p,
            top_k=0 if greedy or sampling.top_k <= 0 else sampling.top_k,
            detokenize=False,
            # The ids the hybrid_engine rollout stops on. They must be passed: an in-process vLLM engine does not
            # stop on the EOS ids it reads from the model's generation config.
            stop_token_ids=response_eos_token_ids(self.tokenizer, getattr(self.engine, "module", None)),
        )
        if self.cfg.return_logprobs:
            kwargs["logprobs"] = 0
        if seed is not None:
            kwargs["seed"] = seed
        return self._vllm.SamplingParams(**kwargs)

    def _request_sampling_params(self, sampling: SamplingConfig, num_prompts: int):
        """Sampling parameters for one ``llm.generate`` call.

        In a tensor-parallel replica every rank runs its own scheduler and must
        sample the same tokens. Without a seed vLLM draws one from numpy's
        global RNG, which the trainer in the same process also advances, so
        give every request a seed that all ranks of the replica derive alike.
        """
        if self._replica_group is None:
            return self._sampling_params(sampling)
        entropy = [self.cfg.seed, self.data_parallel_rank, self.weight_version or 0, self._generate_calls]
        base_seed = int(np.random.SeedSequence(entropy).generate_state(1)[0])
        self._generate_calls += 1
        # vLLM seeds the n samples of a request with seed, seed + 1, ...
        n = sampling.n_samples_per_prompt
        return [self._sampling_params(sampling, seed=base_seed + i * n) for i in range(num_prompts)]

    def _ensure_ready(self) -> None:
        # A level-1 engine kept the last synced weights: wake it without a sync,
        # but make room as sync_weights does.
        if self._sleeping_level == 1 and self._weights_valid:
            self._offload_trainer()
            self._wake(None)
            self._sleeping_level = 0
        if self._sleeping_level or not self._weights_valid:
            raise RuntimeError("VLLMRollout has no current weights; call sync_weights(step) before generate()")

    @torch.no_grad()
    def generate(self, request: RolloutRequest, sampling: SamplingConfig) -> RolloutBatch:
        self._ensure_ready()
        if sampling.continuous_batch_size is not None and not self._warned_continuous:
            logger.warning("VLLMRollout: continuous_batch_size is ignored; vLLM schedules its own batches")
            self._warned_continuous = True

        prompt_ids = request.prompt_ids.cpu()
        prompt_mask = request.prompt_attention_mask.cpu().bool()
        token_lists = [row[mask].tolist() for row, mask in zip(prompt_ids, prompt_mask)]
        token_lists, first = self._share_with_replica(token_lists)
        prompts = [self._vllm.TokensPrompt(prompt_token_ids=ids) for ids in token_lists]
        sampling_params = self._request_sampling_params(sampling, len(prompts))
        with _torch_num_threads(self._vllm_num_threads):
            outputs = self.llm.generate(prompts, sampling_params, use_tqdm=False)
        return self._build_batch(request, sampling, outputs[first:first + prompt_ids.shape[0]])

    def _share_with_replica(self, token_lists: List[List[int]]) -> Tuple[List[List[int]], int]:
        """Give every rank of a tensor-parallel replica the same prompt list.

        With ``external_launcher`` each TP rank runs its own scheduler, so they
        must all schedule the same requests. Returns the replica's prompts and
        the index of this rank's first one.
        """
        if self._replica_group is None:
            return token_lists, 0
        gathered = [None] * self.cfg.tensor_parallel_size
        dist.all_gather_object(gathered, token_lists, group=self._replica_group)
        shared = [ids for part in gathered for ids in part]
        return shared, sum(len(part) for part in gathered[:self.tensor_parallel_rank])

    def _build_batch(self, request: RolloutRequest, sampling: SamplingConfig, outputs) -> RolloutBatch:
        n = sampling.n_samples_per_prompt
        B, T_p = request.prompt_ids.shape
        if len(outputs) != B:
            raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {B} prompts")
        completions = []
        for out in outputs:
            if len(out.outputs) != n:
                raise RuntimeError(f"vLLM returned {len(out.outputs)} completions; expected {n}")
            completions.extend(sorted(out.outputs, key=lambda c: c.index))

        responses = [list(c.token_ids)[:sampling.max_new_tokens] for c in completions]
        longest = max((len(r) for r in responses), default=0)
        T_r = sampling.max_new_tokens if self.cfg.pad_to_max_new_tokens else longest
        pad = self._pad_token_id()
        total = B * n

        response_ids = torch.full((total, T_r), pad, dtype=request.prompt_ids.dtype)
        response_mask = torch.zeros((total, T_r), dtype=request.prompt_attention_mask.dtype)
        log_probs = torch.zeros((total, T_p + T_r), dtype=torch.float32) if self.cfg.return_logprobs else None
        for i, (completion, tokens) in enumerate(zip(completions, responses)):
            if not tokens:
                continue
            response_ids[i, :len(tokens)] = torch.tensor(tokens, dtype=response_ids.dtype)
            response_mask[i, :len(tokens)] = 1
            if log_probs is not None:
                log_probs[i, T_p:T_p + len(tokens)] = torch.tensor(_sampled_logprobs(completion, tokens))

        prompt_rows = request.prompt_ids.cpu().repeat_interleave(n, dim=0)
        prompt_mask_rows = request.prompt_attention_mask.cpu().repeat_interleave(n, dim=0)
        device = request.prompt_ids.device
        input_ids = torch.cat([prompt_rows, response_ids], dim=1).to(device)
        attention_mask = torch.cat([prompt_mask_rows, response_mask], dim=1).to(device)
        routed = None
        if self.cfg.return_routed_experts:
            routed = [_routed_experts(c) for c in completions]
        return RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            response_start_idx=torch.full((total, ), T_p, dtype=torch.long, device=device),
            rollout_log_probs=log_probs.to(device) if log_probs is not None else None,
            routed_experts=routed,
        )

    def shutdown(self) -> None:
        MAILBOX.clear()
        llm = getattr(self, "llm", None)
        self.llm = None
        if llm is not None:
            # vLLM has no public release, and the LLM object can outlive its last reference, so shut down the
            # in-process engine client, which releases the engine and its worker (and does so only once).
            llm.llm_engine.engine_core.shutdown()
        self._reload_trainer()


def _sampled_logprobs(completion, tokens: List[int]) -> List[float]:
    """Log-probability of each sampled token from a vLLM completion."""
    position_logprobs = completion.logprobs
    if position_logprobs is None:
        raise RuntimeError("vLLM returned no logprobs; was SamplingParams.logprobs set?")
    values = []
    for k, token in enumerate(tokens):
        entry = position_logprobs[k][token]
        values.append(float(entry.logprob))
    return values


def _routed_experts(completion) -> Optional[torch.Tensor]:
    routed = getattr(completion, "routed_experts", None)
    if routed is None:
        return None
    return torch.as_tensor(routed)
