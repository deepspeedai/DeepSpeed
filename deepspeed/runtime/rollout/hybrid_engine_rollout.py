# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Rollout engine backed by DeepSpeed's hybrid engine.

Two generation paths:
  1. **model.generate()** (default): delegates to HuggingFace generate.
     Supports sampling (temperature, top_p) and greedy.
  2. **graph capture + DeepSpeedStaticCache**: greedy and sampling
     (temperature, top_k, top_p). Pre-allocates a StaticCache, captures the
     decode forward pass into a graph, and replays it for each decode
     step.  Eliminates kernel launch overhead.
  3. **continuous batching (experimental)**: an opt-in bounded path
     selected through ``SamplingConfig.continuous_batch_size``; greedy or
     sampled like the graph path, with or without graph capture. The captured
     path dispatches each step to the smallest captured width covering its
     highest occupied row. Bucket views start at row 0, so a row retired below
     a live one still rides the wider replay.
"""

import itertools
import math
import time
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from inspect import signature
from typing import Dict, Optional, Set, Tuple

import torch
from torch.multiprocessing.reductions import StorageWeakRef

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.module_inject.segment_ki import (RolloutInvalidatedError, segki_capture, segki_graph_valid,
                                                segki_refresh_pending, segki_replay, segki_tp_rollout)
from deepspeed.runtime.rollout.base import RolloutBatch, RolloutEngine, RolloutRequest, SamplingConfig
from deepspeed.runtime.rollout.continuous_batching import (ContinuousBatchRequest, ContinuousBatchScheduler,
                                                           plan_prefill_buckets)
from deepspeed.runtime.zero.linear import _get_autocast_dtype, _is_autocast_enabled
from deepspeed.utils import logger


@contextmanager
def _full_vocabulary_logits(module):
    """Gather vocabulary logits and find cache users in the same traversal."""
    modules = getattr(module, "modules", None)
    heads = []
    cached = []
    for child in modules() if callable(modules) else ():
        if getattr(child, "is_vocab_parallel_lm_head", False):
            heads.append(child)
        if "_ki_refresh_fns" in vars(child):
            cached.append(child)
    previous = [getattr(head, "gather_output", False) for head in heads]
    for head in heads:
        head.gather_output = True
    try:
        yield cached
    finally:
        for head, gather_output in zip(heads, previous):
            head.gather_output = gather_output


@contextmanager
def _disable_autocast_weight_cache():
    cache_enabled = getattr(torch, "is_autocast_cache_enabled", None)
    cache_setter = getattr(torch, "set_autocast_cache_enabled", None)
    previous = cache_enabled() if cache_enabled is not None else None
    if cache_setter is not None and previous:
        cache_setter(False)
    try:
        yield
    finally:
        if cache_setter is not None and previous is not None:
            cache_setter(previous)


def _agree_on_forward(decision, groups, device):
    """Reach all ranks of a forward, even across partially overlapping groups."""
    # A single ordinary group needs just this reduction. A member in
    # multiple groups asks its single-group peers to propagate further.
    propagate = 3
    if len(groups) > 1:
        groups = sorted(groups, key=lambda group: tuple(dist.get_all_ranks_from_group(group)))
    flag = torch.full((), decision if len(groups) == 1 else propagate, dtype=torch.int32, device=device)
    for group in groups:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
    if len(groups) == 1:
        result = flag.item()
        if result != propagate:
            return result

    # Each rank advertises the peers it needs (1) and its own vote (2).
    # When no outstanding peer remains, the whole connected component has
    # voted. Every participant retires that group at the same collective.
    peers = [0] * dist.get_world_size()
    for group in groups:
        for rank in dist.get_all_ranks_from_group(group):
            peers[rank] = 1
    peers[dist.get_rank()] = 2
    votes = torch.tensor([decision, *peers], dtype=torch.int32, device=device)
    while groups:
        remaining = []
        for group in groups:
            dist.all_reduce(votes, op=dist.ReduceOp.MAX, group=group)
            if (votes[1:] == 1).any().item():
                remaining.append(group)
        groups = remaining
    return votes[0].item()


class _GraphCaptureFailed(Exception):
    """Wraps an error raised while a decode forward is recorded into a graph."""


class _ForwardProfiler:
    """Measure top-level model forwards without synchronizing each call."""

    def __init__(self, accelerator):
        self.event_type = accelerator.Event
        self.use_host_timer = accelerator.use_host_timers()
        # Host intervals are only reliable when there is no asynchronous device
        # work, as on CPU. MPS exposes events but cannot time them, so its host
        # intervals would measure enqueue latency rather than model execution.
        self.is_available = not self.use_host_timer or self.event_type is None
        self.active_start = None
        self.measurements = []

    def register(self, module):
        if not self.is_available:
            return ()
        pre_handle = module.register_forward_pre_hook(self._start_forward)
        post_handle = module.register_forward_hook(self._end_forward)
        return pre_handle, post_handle

    def get_stage_times(self):
        if not self.measurements:
            return None, None, 0

        durations = [self._elapsed_time(start, end) for start, end in self.measurements]
        return durations[0], sum(durations[1:]), len(durations) - 1

    def _start_forward(self, _module, _args):
        self.active_start = self._record_time()

    def _end_forward(self, _module, _args, _output):
        end = self._record_time()
        self.measurements.append((self.active_start, end))
        self.active_start = None

    def _record_time(self):
        if self.use_host_timer:
            return time.perf_counter()
        event = self.event_type(enable_timing=True)
        event.record()
        return event

    def _elapsed_time(self, start, end):
        if self.use_host_timer:
            return (end - start) * 1000.0
        return start.elapsed_time(end)


class GlobalWorkRemaining:
    """Rendezvous a local work flag over a distributed process group."""

    def __init__(self, process_group=None):
        self.process_group = process_group

    def __call__(self, local_work_remaining):
        work_remaining = torch.as_tensor(local_work_remaining, dtype=torch.int32).clone()
        if dist.is_initialized() and dist.get_world_size(group=self.process_group) > 1:
            dist.all_reduce(work_remaining, op=dist.ReduceOp.MAX, group=self.process_group)
        return bool(work_remaining.item())


class _GlobalEosStoppingCriteria:
    """Stop all local sequences only after every rank has observed EOS."""

    def __init__(self, response_start, eos_token_id, work_remaining):
        self.response_start = response_start
        self.eos_token_ids = torch.as_tensor(eos_token_id).flatten()
        self.work_remaining = work_remaining

    def __call__(self, input_ids, scores, **kwargs):  # noqa: ARG002
        response_ids = input_ids[:, self.response_start:]
        eos_token_ids = self.eos_token_ids.to(device=input_ids.device, dtype=input_ids.dtype)
        sequence_has_eos = (response_ids.unsqueeze(-1) == eos_token_ids).any(dim=-1).any(dim=-1)
        local_work_remaining = (~sequence_has_eos).any().to(dtype=torch.int32)
        global_work_remaining = self.work_remaining(local_work_remaining)
        # This is a rank-global decision, so a scalar preserves the same
        # behavior for every local sequence and remains compatible with older
        # Transformers releases that apply Python ``any`` to criterion results.
        return not global_work_remaining


@dataclass
class HybridEngineRolloutConfig:
    """Configuration for HybridEngineRollout.

    ``align_decode_fronts`` is opt-in. When false, continuous batching keeps
    the existing equal-width padded layout. Requests may still have different
    effective lengths in their attention masks, but their physical decode
    fronts are not right-aligned or compacted. When true, the rollout uses
    effective prompt lengths to align physical decode fronts.

    Cache trimming is opt-in because it copies the live cache columns after
    each reclaim. Without it, the rollout trims only when the cache would
    otherwise exhaust and a dead prefix can be reclaimed.

    ``graph_capture_batch_sizes`` controls the captured-batch ladder of the
    continuous graph path. The loop dispatches each step to the smallest
    captured width covering the highest occupied row, so a request arriving on
    its own replays a one-row graph instead of the full batch. That width also
    covers the vacant rows below the highest one, so a retired middle slot keeps
    the step on the wider graph. Defaults to the powers of two up to
    ``max_batch_size`` plus ``max_batch_size`` itself. Capture is lazy: a bucket
    is captured the first time the loop needs it, and the decision is agreed
    over the model-parallel groups before each capture, not per replay, as the
    capture runs forwards that hold their collectives. A bucket whose capture
    fails runs that forward eagerly instead only when no such group shares it;
    under tensor parallelism the rollout fails rather than desynchronizing the
    groups.
    """
    use_graph_capture: bool = False
    enable_profiling: bool = False
    use_shared_prefill: bool = False
    align_decode_fronts: bool = False
    # Apply segment-KI kernel injection to the engine's module at rollout
    # construction. Fuses comm-free projection+activation segments into
    # single GEMM+custom-kernel calls (MLP gate|up and GDN input projections).
    enable_cache_trimming: bool = False
    continuous_cache_capacity: Optional[int] = None
    adaptive_prefill: bool = False
    prefill_fixed_cost_ms: float = 25.0
    prefill_token_cost_ms: float = 0.1
    prefill_attention_cost_ms: float = 0.01
    prefill_kv_cost_ms: float = 0.04
    continuous_decode_cost_ms: float = 10.0
    prefill_max_tokens: Optional[int] = 65536
    # PR-local switches; kept after every upstream field so the legacy
    # positional constructor contract (#8786's test) keeps holding
    use_segki: bool = False
    graph_capture_batch_sizes: Optional[Tuple[int, ...]] = None


@dataclass
class _DecodeBucket:
    """Captured decode forward for one batch width.

    The buffers are views of the rollout's master buffers, so the per-row state the
    scheduler writes (tokens, positions, validity, write positions) is visible to every
    bucket that covers those rows. The views always start at row 0: a bucket covers every
    row below ``width``, including vacant slots, because a replayed forward cannot skip
    the rows in between. ``logits`` is the tensor the captured forward returns and the
    graph overwrites in place on every replay.
    """

    width: int
    input_ids: torch.Tensor
    causal_attention: torch.Tensor
    position_ids: torch.Tensor
    write_positions: torch.Tensor
    graph: object = None
    logits: Optional[torch.Tensor] = None
    disabled: bool = False


@dataclass
class _ContinuousGraphState:
    """Captured graphs and static buffers shared by rollouts with the same shapes."""

    signature: tuple
    ladder: Tuple[int, ...]
    cache: object
    static_input: torch.Tensor
    static_attention: torch.Tensor
    static_causal_attention: torch.Tensor
    static_position_ids: torch.Tensor
    static_write_positions: torch.Tensor
    static_cache_position: torch.Tensor
    decode: Dict[int, _DecodeBucket] = field(default_factory=dict)
    captures: int = 0
    # Widths whose capture decision the model-parallel groups already took. Every rank
    # updates it after the same consensus, and the width the loop is using comes from the
    # shared schedule, so the rendezvous condition below is shared rather than rank-local.
    capture_agreed: Set[int] = field(default_factory=set)

    def graphs_valid(self):
        # Every width shares the same KV cache, including a width that
        # has not been captured yet when another rollout retires a graph.
        return all(segki_graph_valid(bucket.graph) for bucket in self.decode.values())


@dataclass
class _StaticGraphState:
    signature: tuple
    cache: object
    # Hybrid models only: the HF prefill cache whose linear-attention slots the
    # decode cache binds. Each call prefills into it, so the graph's GDN reads
    # keep their captured addresses.
    prefill_cache: object
    write_position: torch.Tensor
    static_input: torch.Tensor
    static_attention: torch.Tensor
    token_buffer: torch.Tensor
    # Token positions the repetition penalty counts.
    penalized_tokens: torch.Tensor
    # Rows that have produced EOS.
    finished: torch.Tensor
    # The EOS ids the captured step reads; the state keeps them alive for the graph.
    eos_ids: torch.Tensor = None
    graph: object = None


class HybridEngineRollout(RolloutEngine):
    """Rollout engine using DeepSpeed hybrid engine.

    Args:
        engine: DeepSpeed engine wrapping the model.
        tokenizer: HuggingFace tokenizer (must have pad_token_id or eos_token_id).
        cfg: Optional HybridEngineRolloutConfig.
    """

    # Decode steps between the graph path's EOS checks, each of which waits for the device.
    _EOS_CHECK_INTERVAL = 16

    def __init__(self, engine, tokenizer, cfg=None):
        self.engine = engine
        self.tokenizer = tokenizer
        self.use_graph_capture = getattr(cfg, 'use_graph_capture', False) if cfg else False
        self.enable_profiling = getattr(cfg, 'enable_profiling', False) if cfg else False
        self.use_shared_prefill = getattr(cfg, 'use_shared_prefill', False) if cfg else False
        self.align_decode_fronts = getattr(cfg, 'align_decode_fronts', False) if cfg else False
        self.adaptive_prefill = getattr(cfg, 'adaptive_prefill', False) if cfg else False
        for name, default in (("prefill_fixed_cost_ms", 25.0), ("prefill_token_cost_ms", 0.1),
                              ("prefill_attention_cost_ms", 0.01), ("prefill_kv_cost_ms",
                                                                    0.04), ("continuous_decode_cost_ms", 10.0)):
            value = getattr(cfg, name, default) if cfg else default
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            setattr(self, name, value)
        self.prefill_max_tokens = getattr(cfg, 'prefill_max_tokens', 65536) if cfg else 65536
        if self.prefill_max_tokens is not None:
            if not isinstance(self.prefill_max_tokens, int) or self.prefill_max_tokens <= 0:
                raise ValueError("prefill_max_tokens must be a positive integer or None")
        self.enable_cache_trimming = getattr(cfg, 'enable_cache_trimming', False) if cfg else False
        self.continuous_cache_capacity = getattr(cfg, 'continuous_cache_capacity', None) if cfg else None
        self._last_profile = None
        self._continuous_graph_state = None
        self._static_graph_state = None
        self._last_continuous_stats = None
        self._generation_defaults = None

        self.graph_capture_batch_sizes = getattr(cfg, 'graph_capture_batch_sizes', None) if cfg else None
        self.use_segki = cfg is not None and getattr(cfg, 'use_segki', False)
        if self.use_segki:
            self._segki_report = self._apply_segki()
        else:
            self._segki_report = None

    def refresh_weights(self) -> None:
        """Handshake for in-place weight updates (arena / reshard syncs).

        Drops the injected forwards' derived-weight caches. The weights
        themselves are read live, so only the derived tensors go stale.
        With segKI, the retained decode graphs capture those tensors'
        addresses, so they are released here too (re-captured on the next
        rollout) -- replays would otherwise read freed memory. Interim
        cost: that rollout re-captures each ladder bucket it uses, so up
        to one capture per width in ``graph_capture_batch_sizes``.
        Composite fallbacks and stateless kernels read live parameters,
        so in-place updates preserve their graphs when no other installer
        holds derived weights.

        Installed modules refresh their registered weight caches, and each
        shared backend with derived state is refreshed once. A concurrent
        tensor-parallel graph can keep its old allocations if the backend
        supports it. Otherwise the refresh waits for that rollout to exit
        and generate() rejects requests that need the pending weights.
        Keep each model's weights stable until its participating ranks finish.
        """
        from deepspeed.module_inject.segment_ki import _refresh_at_boundary, segki_injected
        # Resolve through the engine like every other module access; unit
        # tests hand us SimpleNamespace(module=...) engines.
        module = getattr(self.engine, "module", None)
        if module is None:
            module = getattr(self, "module", None)
        # Another rollout over the same model may have installed the kernels.
        if module is None or not segki_injected(module):
            return

        _refresh_at_boundary(module, self._release_graphs)

    def _release_graphs(self):
        self._continuous_graph_state = None
        self._static_graph_state = None

    def _apply_segki(self):
        """Apply segment-KI kernel injection to the wrapped module.

        Returns the injection report dict, or None if the module is not
        supported (unsupported architectures pass through silently).
        """
        try:
            from deepspeed.module_inject.segment_ki import apply_segment_ki
        except ImportError:
            return None
        report = apply_segment_ki(self.engine.module)
        if isinstance(report, dict) and report.get('segments_replaced', 0) == 0 \
                and report.get('segments_found', 0) == 0:
            # No segments found: model architecture not supported, not an error
            return report
        return report

    @torch.no_grad()
    def generate(self, request: RolloutRequest, sampling: SamplingConfig) -> RolloutBatch:
        """Generate a batch. Keep the weights stable for the entire call.

        Raises:
            RolloutInvalidatedError: Derived weights are awaiting refresh,
                or an active graph or its KV state became invalid. No partial
                batch is returned. Coordinate retries across ranks and restart
                from the prompt after a successful update.
        """
        # Once per call is enough: the ranks then run the same forwards and draw the same samples.
        self._sync_rng_across_tp()
        module = self.engine.module
        with _full_vocabulary_logits(module) as cached:
            access = nullcontext()
            if cached:
                local_graph = self.use_graph_capture and not self._capture_groups(module)
                access = segki_tp_rollout(module, layers=cached, interruptible=local_graph)
            with access:
                if sampling.continuous_batch_size is not None:
                    return self._generate_continuous(request, sampling, sampling.continuous_batch_size)
                return self._generate_batched(request, sampling)

    def _tensor_parallel_size(self):
        """Return the AutoTP size from the engine, or from DeepSpeed's tensor-parallel group for wrapped engines."""
        autotp_size = getattr(self.engine, "autotp_size", None)
        size = autotp_size() if callable(autotp_size) else autotp_size
        if isinstance(size, int):
            return size
        if not dist.is_initialized():
            return 1
        from deepspeed.utils import groups
        try:
            size = groups.get_tensor_model_parallel_world_size()
        except AssertionError:
            return 1
        logger.warning_once("HybridEngineRollout: the engine does not report autotp_size(); using the size of "
                            f"DeepSpeed's tensor-parallel group ({size}) to share the random state.")
        return size

    def _sync_rng_across_tp(self):
        """Share the random state across each AutoTP group, so that its ranks sample the same tokens."""
        if self._tensor_parallel_size() <= 1:
            return
        from deepspeed.utils import groups

        accelerator = get_accelerator()
        state = accelerator.get_rng_state().to(accelerator.current_device_name())
        dist.broadcast(state,
                       groups.get_tensor_model_parallel_src_rank(),
                       group=groups.get_tensor_model_parallel_group())
        accelerator.set_rng_state(state.cpu())

    def _generation_kwargs(self, sampling, attention_mask, pad_token_id, module=None):
        zero3_sync = self._zero3_work_remaining()
        eos_token_ids = self._eos_token_ids()
        # A single id stays a scalar, as generate() and generation-config preparers received it before.
        eos_token_ids = eos_token_ids[0] if len(eos_token_ids) == 1 else (eos_token_ids or None)
        stopping_criteria = None
        if zero3_sync is not None and eos_token_ids is not None:
            stopping_criteria = [_GlobalEosStoppingCriteria(attention_mask.shape[1], eos_token_ids, zero3_sync)]
        kwargs = {
            "attention_mask": attention_mask,
            "max_new_tokens": sampling.max_new_tokens,
            # generate() takes this in place of generation_config.eos_token_id, so pass every EOS id.
            "eos_token_id": None if zero3_sync is not None else eos_token_ids,
            "stopping_criteria": stopping_criteria,
            # The group-aware criterion already synchronizes ZeRO-3 parameter gathers.
            "synced_gpus": False if zero3_sync is not None else None,
            **self._hf_sampling_kwargs(sampling),
            "pad_token_id": pad_token_id,
        }
        if module is not None:
            prepare = getattr(module, "_prepare_generation_config", None)
            if callable(prepare) and "use_model_defaults" in signature(prepare).parameters:
                kwargs["use_model_defaults"] = False
        return kwargs

    def _generate_batched(self, request, sampling, mask_padding=True):
        device = request.prompt_ids.device
        B = request.prompt_ids.shape[0]
        n = sampling.n_samples_per_prompt
        total = B * n
        prompt_len = request.prompt_ids.shape[1]
        max_new_tokens = sampling.max_new_tokens
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("The tokenizer must define pad_token_id or eos_token_id")

        module = self.engine.module

        if self.enable_profiling:
            accelerator = get_accelerator()
            accelerator.synchronize()
            profile_start = time.perf_counter()

        # Expand prompts for n samples per prompt
        if n > 1:
            prompt_ids = request.prompt_ids.repeat_interleave(n, dim=0)
            prompt_attn = request.prompt_attention_mask.repeat_interleave(n, dim=0)
        else:
            prompt_ids = request.prompt_ids
            prompt_attn = request.prompt_attention_mask

        # The injected decode-attention kernel attends every cached slot up
        # to write_pos unconditionally, so padded prompts must ride the SDPA
        # path (which masks pad positions natively). One host sync per
        # generate call; the decode loop itself stays sync-free.
        module._ki_prompt_padded = bool((prompt_attn == 0).any().item())

        if self.enable_profiling:
            accelerator.synchronize()
            expansion_end = time.perf_counter()

        is_greedy = sampling.temperature <= 0.0

        # Master's graph-capture gating (#8980 + #8939): the local variable
        # is the config value narrowed by the accelerator capability check.
        # No is_greedy gate — #8939 added sampling to the graph path; the
        # token selector runs outside the captured graph (~0.9% decode cost).
        use_graph_capture = self.use_graph_capture
        if use_graph_capture and not get_accelerator().is_graph_capture_supported():
            # Same opt-in as the HybridEngine graph cache and the continuous
            # rollout path: falling back keeps backends that only expose a
            # graph API on the eager path.
            logger.warning_once("HybridEngineRollout: graph capture is not supported on the current accelerator; "
                                "falling back to eager generation.")
            use_graph_capture = False
        if use_graph_capture and self._zero3_partitioned():
            # ZeRO-3 gathers fresh parameter buffers per forward, so a replayed graph
            # would read the weights gathered at capture time. The eager path below
            # handles ZeRO-3 synchronization instead.
            logger.warning_once("HybridEngineRollout: graph capture is not supported with ZeRO-3 partitioned "
                                "weights; falling back to eager generation.")
            use_graph_capture = False

        forward_profiler = None
        forward_profile_handles = []
        if self.enable_profiling and not use_graph_capture:
            forward_profiler = _ForwardProfiler(accelerator)
            forward_profile_handles = forward_profiler.register(module)

        shared_prefill_handles = []
        try:
            if self.use_shared_prefill and n > 1:
                if self.use_graph_capture:
                    raise RuntimeError("Shared prefill does not support graph capture")
                self.engine.prepare_shared_prefill(B, n, prompt_len)
                shared_prefill_handles = self._register_shared_prefill_hooks(module, B, n)
            # Padded prompts fall back to module.generate ONLY when our
            # kernels cannot honor the mask: hybrid prefill feeds GDN a
            # None mask (pad positions corrupt conv-state init), and the
            # injected segKI decode kernels attend every cached slot
            # unconditionally. Standard graph users keep master's padded
            # behavior — the mask flows through prefill and the decode
            # static_attn buffer.
            # mock modules in tests carry no config — default to standard
            _cfg = getattr(module, "config", None)
            layer_types = getattr(getattr(_cfg, "text_config", _cfg), "layer_types", None) or []
            needs_pad_fallback = module._ki_prompt_padded and ("linear_attention" in layer_types or self.use_segki)
            if use_graph_capture and not needs_pad_fallback:
                output_ids = self._generate_graph(prompt_ids, prompt_attn, max_new_tokens, pad_token_id, module,
                                                  device, sampling)
            else:
                self._check_eager_refresh(module, device)
                generate_kwargs = self._generation_kwargs(sampling, prompt_attn, pad_token_id,
                                                          module if self.adaptive_prefill else None)
                output_ids = module.generate(prompt_ids, **generate_kwargs)
        finally:
            for handle in shared_prefill_handles:
                handle.remove()
            for handle in forward_profile_handles:
                handle.remove()

        if self.enable_profiling:
            accelerator.synchronize()
            generation_end = time.perf_counter()

        # ZeRO-3 generation ignores EOS in the decode loop so every rank runs the same
        # number of parameter-gather collectives. Restore the usual generation semantics
        # before returning: retain the first EOS in each response and replace every later
        # token with padding.
        output_ids, response_attn = self._pad_after_eos(
            output_ids,
            response_start=prompt_len,
            eos_token_id=self._eos_token_ids() or None,
            pad_token_id=pad_token_id,
            mask_padding=mask_padding,
        )

        # Build attention mask: pad positions (both left padding from prompt
        # and right padding from EOS / shorter sequences) are 0.
        response_start = prompt_len
        attention_mask = (output_ids != pad_token_id).long()
        attention_mask[:, response_start:] = response_attn
        for i in range(total):
            prompt_valid = request.prompt_attention_mask[i // n if B > 1 else 0]
            attention_mask[i, :prompt_len] = prompt_valid

        rollout_batch = RolloutBatch(
            input_ids=output_ids,
            attention_mask=attention_mask,
            response_start_idx=torch.full((total, ), response_start, dtype=torch.long, device=device),
        )

        if self.enable_profiling:
            accelerator.synchronize()
            post_processing_end = time.perf_counter()
            prompt_expansion_ms = (expansion_end - profile_start) * 1000.0
            generation_ms = (generation_end - expansion_end) * 1000.0
            post_processing_ms = (post_processing_end - generation_end) * 1000.0
            total_ms = (post_processing_end - profile_start) * 1000.0
            prefill_forward_ms = None
            decode_forward_ms = None
            num_decode_forwards = 0
            if forward_profiler is not None:
                prefill_forward_ms, decode_forward_ms, num_decode_forwards = forward_profiler.get_stage_times()
            generation_overhead_ms = generation_ms
            if prefill_forward_ms is not None:
                generation_overhead_ms -= prefill_forward_ms + decode_forward_ms
                generation_overhead_ms = max(0.0, generation_overhead_ms)
            response_length = int(output_ids.shape[1] - prompt_len)
            num_generated_tokens = int(output_ids.shape[0] * response_length)
            tokens_per_second = 0.0
            if total_ms > 0.0:
                tokens_per_second = num_generated_tokens / (total_ms / 1000.0)
            self._last_profile = {
                "prompt_expansion_ms": prompt_expansion_ms,
                "generation_ms": generation_ms,
                "prefill_forward_ms": prefill_forward_ms,
                "decode_forward_ms": decode_forward_ms,
                "generation_overhead_ms": generation_overhead_ms,
                "num_decode_forwards": num_decode_forwards,
                "post_processing_ms": post_processing_ms,
                "total_ms": total_ms,
                "num_generated_tokens": num_generated_tokens,
                "tokens_per_second": tokens_per_second,
                "batch_size": B,
                "num_samples_per_prompt": n,
                "prompt_length": prompt_len,
                "response_length": response_length,
            }

        return rollout_batch

    @torch.no_grad()
    def _generate_continuous(self, request, sampling, max_batch_size):
        """Generate independent greedy requests in an experimental continuous batch.

        Continuous batching currently requires one prompt row per request and
        greedy decoding. Completed rows retire immediately and pending prompts
        prefill into the released rows before the next decode step.
        """
        select_next_tokens = self._token_selector(sampling)
        profile = self._start_continuous_profile() if self.enable_profiling else None
        original_request = request
        batch_size = request.prompt_ids.shape[0]
        effective_lengths = self._validate_continuous_inputs(request, sampling, max_batch_size)
        use_graph_capture = self.use_graph_capture
        if use_graph_capture and not get_accelerator().is_graph_capture_supported():
            # The eager continuous path is a full fallback, so keep it instead
            # of aborting when the backend has not opted into graph capture.
            logger.warning_once("HybridEngineRollout: graph capture is not supported on the current accelerator; "
                                "falling back to eager continuous batching.")
            use_graph_capture = False
        if use_graph_capture and self._zero3_partitioned():
            # ZeRO-3 gathers fresh parameter buffers per forward, so a replayed graph
            # would read the weights gathered at capture time, and the eager continuous
            # loop retires rows on rank-local EOS, which would leave peers waiting in
            # later parameter gathers.
            raise ValueError("continuous graph capture does not support ZeRO-3 partitioned weights")
        module = self.engine.module
        prepared_generation_config = None
        if self.adaptive_prefill and dist.is_initialized() and dist.get_world_size() > 1:
            raise ValueError("adaptive prefill currently supports single-process rollouts only")
        align_decode_fronts = self.adaptive_prefill or self.align_decode_fronts
        if self.adaptive_prefill:
            generation_config = getattr(module, "generation_config", None)
            if generation_config is not None:
                from transformers import GenerationConfig, GenerationMixin, PretrainedConfig
                # HF can refresh untouched defaults from legacy model settings during generate().
                prepare_config = getattr(module, "_prepare_generation_config", None)
                if callable(prepare_config):
                    native_prepare = getattr(prepare_config, "__func__",
                                             None) is GenerationMixin._prepare_generation_config
                    needs_prepare = not native_prepare or getattr(generation_config, "cache_implementation",
                                                                  None) == "hybrid"
                    if getattr(generation_config, "_from_model_config", False):
                        legacy_settings = getattr(module.config, "_get_non_default_generation_parameters", None)
                        needs_prepare = needs_prepare or not callable(legacy_settings) or bool(legacy_settings())
                    if needs_prepare:
                        pad_token_id = self.tokenizer.pad_token_id
                        if pad_token_id is None:
                            pad_token_id = self.tokenizer.eos_token_id
                        overrides = self._generation_kwargs(sampling, request.prompt_attention_mask, pad_token_id,
                                                            module)
                        # generate() consumes these arguments before preparing its generation config.
                        overrides.pop("stopping_criteria")
                        overrides.pop("synced_gpus")
                        request_mask = overrides["attention_mask"]
                        mask_snapshot = request_mask.clone()
                        generation_config, model_kwargs = prepare_config(None, **overrides)
                        # generate() would use a replaced, edited or dropped mask, while CB routes plan
                        # from the request mask.
                        prepared_mask = model_kwargs.pop("attention_mask", None)
                        mask_replaced = prepared_mask is not request_mask
                        mask_edited = not mask_replaced and not torch.equal(request_mask, mask_snapshot)
                        if model_kwargs or mask_replaced or mask_edited:
                            raise ValueError("adaptive prefill does not support custom generation model kwargs")
                        # CB routes read these settings from the request, while generate() reruns the preparer.
                        for name, value in overrides.items():
                            if hasattr(generation_config, name) and getattr(generation_config, name) != value:
                                raise ValueError(f"adaptive prefill does not support a generation preparer that "
                                                 f"changes {name}")
                    prepared_generation_config = generation_config
                if self._generation_defaults is None:
                    defaults = GenerationConfig.from_model_config(PretrainedConfig())
                    get_defaults = getattr(defaults, "_get_default_generation_params", None)
                    if callable(get_defaults):
                        for name, value in get_defaults().items():
                            if getattr(defaults, name) is None:
                                setattr(defaults, name, value)
                    self._generation_defaults = defaults
                defaults = self._generation_defaults
                supported_settings = {
                    "max_length", "max_new_tokens", "do_sample", "temperature", "top_p", "top_k", "bos_token_id",
                    "eos_token_id", "pad_token_id", "repetition_penalty", "transformers_version"
                }
                # CB implements repetition penalty; other HF processors can change tokens across routes.
                uses_global_defaults = hasattr(defaults, "_get_default_generation_params")
                for name, value in vars(generation_config).items():
                    if name.startswith("_") or name in supported_settings:
                        continue
                    if uses_global_defaults and value is None:
                        value = getattr(defaults, name, None)
                    if not hasattr(defaults, name) or value != getattr(defaults, name):
                        raise ValueError(f"adaptive prefill does not support non-default generation setting: {name}")
        if align_decode_fronts:
            prompt_lengths = dict(enumerate(map(int, effective_lengths)))
        else:
            prompt_lengths = dict.fromkeys(range(batch_size), request.prompt_ids.shape[1])
        prompt_len = max(prompt_lengths.values())
        if self.adaptive_prefill and self.prefill_max_tokens is not None and prompt_len > self.prefill_max_tokens:
            raise ValueError("a prompt exceeds the prefill token limit; increase the configured limit")
        if use_graph_capture:
            requests = tuple(
                RolloutRequest(request.prompt_ids[index:index + 1], request.prompt_attention_mask[index:index + 1])
                for index in range(batch_size))
            return self._generate_continuous_graph(original_request,
                                                   requests,
                                                   sampling,
                                                   max_batch_size,
                                                   prompt_lengths=prompt_lengths,
                                                   generation_config=prepared_generation_config,
                                                   profile=profile)

        max_positions = getattr(module.config, "max_position_embeddings", None)
        if max_positions is not None:
            if any(length + sampling.max_new_tokens > max_positions for length in prompt_lengths.values()):
                raise ValueError("continuous batching request exceeds the model maximum position embeddings")
        if self.continuous_cache_capacity is not None:
            if self.continuous_cache_capacity < prompt_len:
                raise ValueError("continuous_cache_capacity must be at least the padded prompt length")
            max_cache_len = self.continuous_cache_capacity
        else:
            max_cache_len = (prompt_len +
                             sampling.max_new_tokens if align_decode_fronts else self._estimate_continuous_cache_len(
                                 prompt_len, [sampling.max_new_tokens] * batch_size, max_batch_size))
        if max_positions is not None and max_cache_len > max_positions:
            raise ValueError("continuous batching cache exceeds the model maximum position embeddings")
        if getattr(module, "_supports_cache_class", None) is False:
            raise ValueError("continuous batching requires a model with cache-class support; use the default "
                             "generate() path or upgrade transformers")

        use_batched = False
        if self.adaptive_prefill:
            full_width = request.prompt_ids.shape[1]
            full_tokens_fit = self.prefill_max_tokens is None or request.prompt_ids.numel() <= self.prefill_max_tokens
            full_positions_fit = max_positions is None or full_width + sampling.max_new_tokens <= max_positions
            if (batch_size <= max_batch_size and full_tokens_fit and full_positions_fit
                    and self.continuous_cache_capacity is None and not self.enable_cache_trimming):
                prefill_cost = self._prefill_cost_function(module)
                batched_cost = prefill_cost(batch_size, full_width, include_kv=False)
                decode_cost = self.continuous_decode_cost_ms * (sampling.max_new_tokens - 1)
                # Every partition pays at least one Forward plus each request's unpadded work.
                # If ordinary generation already beats that bound, there is no reason to run DP.
                if min(prompt_lengths.values()) == prompt_len:
                    lower_bound = prefill_cost(batch_size, prompt_len)
                else:
                    lower_bound = self.prefill_fixed_cost_ms + sum(
                        prefill_cost(1, length) - self.prefill_fixed_cost_ms for length in prompt_lengths.values())
                use_batched = batched_cost <= lower_bound + decode_cost
                if not use_batched:
                    _, bucket_cost = plan_prefill_buckets(list(prompt_lengths.values()), prefill_cost,
                                                          self.prefill_max_tokens)
                    use_batched = batched_cost <= bucket_cost + decode_cost
        if use_batched:
            # A bounded rollout with no pending rows can use the existing batch path.
            output = self._generate_batched(request, replace(sampling, continuous_batch_size=None), mask_padding=False)
            self._last_continuous_stats = None
            if self.enable_profiling:
                total_ms = (self._profile_start(profile) - profile["start"]) * 1000
                profile = self._last_profile
                routing_ms = total_ms - profile["total_ms"]
                profile["generation_ms"] += routing_ms
                profile["generation_overhead_ms"] += routing_ms
                profile["total_ms"] = total_ms
                profile["generation_strategy"] = "batched"
                generated_tokens = int(output.attention_mask[:, request.prompt_ids.shape[1]:].sum().item())
                profile["num_generated_tokens"] = generated_tokens
                total_ms = profile["total_ms"]
                profile["tokens_per_second"] = generated_tokens * 1000 / total_ms if total_ms > 0 else 0.0
                profile["active_batch_size"] = batch_size
                profile["continuous_batch_size"] = max_batch_size
            return output

        self._check_eager_refresh(module, request.prompt_ids.device)
        if self.enable_profiling and profile is None:
            profile = self._start_continuous_profile()
        profile_accelerator = profile["accelerator"] if profile is not None else None
        profile_start = profile["start"] if profile is not None else None

        from transformers import StaticCache
        from deepspeed.utils.static_cache import DeepSpeedStaticCache

        requests = tuple(
            RolloutRequest(request.prompt_ids[index:index + 1], request.prompt_attention_mask[index:index + 1])
            for index in range(batch_size))
        device = requests[0].prompt_ids.device
        model_dtype = next(module.parameters()).dtype
        select_next_tokens = self._token_selector(sampling)
        repetition_penalty = self._repetition_penalty(module)

        scheduler_start = self._profile_start(profile)
        scheduler = ContinuousBatchScheduler(max_batch_size, sampling.max_new_tokens)
        request_by_id = {}
        responses = {}
        request_order = (sorted(range(len(requests)), key=lambda request_id: -prompt_lengths[request_id])
                         if align_decode_fronts else range(len(requests)))
        for request_id in request_order:
            request = requests[request_id]
            scheduler.submit(ContinuousBatchRequest(request_id))
            request_by_id[request_id] = request
            responses[request_id] = []
        self._profile_end(profile, "scheduler_overhead_ms", scheduler_start)

        cache_start = self._profile_start(profile)
        # Layers are sized by the first prefill because AutoTP shards KV heads per rank.
        cache = DeepSpeedStaticCache(module.config, max_cache_len=max_cache_len)
        write_positions = torch.full((max_batch_size, ), -1, dtype=torch.long, device=device)
        cache.set_write_position(write_positions)
        attention_mask = torch.zeros((max_batch_size, max_cache_len), dtype=torch.long, device=device)
        stats = {
            "cache_capacity": max_cache_len,
            "peak_cache_length": prompt_len,
            "trim_count": 0,
            "trimmed_columns": 0,
            "trim_latency_ms": 0.0,
            "decode_steps": 0,
        }
        next_tokens = {}
        logical_positions = dict(prompt_lengths)
        cache_position = prompt_len
        span_starts = [0] * max_batch_size

        self._profile_end(profile, "cache_management_overhead_ms", cache_start)
        scheduler_start = self._profile_start(profile)
        update = scheduler.schedule()
        self._profile_end(profile, "scheduler_overhead_ms", scheduler_start)

        while update.active:
            if profile is not None:
                profile["active_batch_sizes"].append(len(update.active))
            cache_start = self._profile_start(profile)
            keep_slots = torch.tensor(update.keep_slots, dtype=torch.long, device=device)
            survivor_count = keep_slots.numel()
            if survivor_count:
                if update.retired:
                    cache.compact(keep_slots)
                    identity = torch.arange(survivor_count, dtype=torch.long, device=device)
                    if not torch.equal(keep_slots, identity):
                        survivor_attention = attention_mask.index_select(0, keep_slots).clone()
                        attention_mask[:survivor_count].copy_(survivor_attention)
                    attention_mask[survivor_count:].zero_()
                    if align_decode_fronts:
                        span_starts[:survivor_count] = [span_starts[index] for index in update.keep_slots]
                        span_starts[survivor_count:] = [0] * (max_batch_size - survivor_count)

                dead_prefix = 0
                if self.enable_cache_trimming:
                    if align_decode_fronts:
                        dead_prefix = min(span_starts[:survivor_count])
                    else:
                        trim_threshold = max(1, prompt_len)
                        dead_prefix = self._continuous_dead_prefix(attention_mask, survivor_count)
                        if dead_prefix < trim_threshold and cache_position < max_cache_len - trim_threshold:
                            dead_prefix = 0
                elif cache_position >= max_cache_len:
                    if align_decode_fronts:
                        dead_prefix = min(span_starts[:survivor_count])
                    else:
                        dead_prefix = self._continuous_dead_prefix(attention_mask, survivor_count)
                if dead_prefix:
                    if update.admitted:
                        longest_admitted = max(prompt_lengths[request.request_id] for request in update.admitted)
                        dead_prefix = min(dead_prefix, max(0, cache_position - longest_admitted))
                    trim_start = None
                    if profile_accelerator is not None:
                        profile_accelerator.synchronize()
                        trim_start = time.perf_counter()
                    moved_bytes = sum((layer.keys[:, :, dead_prefix:, :].numel() * layer.keys.element_size() +
                                       layer.values[:, :, dead_prefix:, :].numel() * layer.values.element_size())
                                      for layer in cache.layers)
                    moved_bytes += attention_mask[:, dead_prefix:].numel() * attention_mask.element_size()
                    cache.trim_left(dead_prefix)
                    remaining_columns = max_cache_len - dead_prefix
                    if remaining_columns:
                        attention_mask[:, :remaining_columns].copy_(attention_mask[:, dead_prefix:].clone())
                    attention_mask[:, remaining_columns:].zero_()
                    write_positions[:survivor_count].sub_(dead_prefix)
                    cache_position -= dead_prefix
                    stats["trim_count"] += 1
                    stats["trimmed_columns"] += dead_prefix
                    stats["trim_bytes_moved"] = stats.get("trim_bytes_moved", 0) + moved_bytes
                    if profile_accelerator is not None:
                        profile_accelerator.synchronize()
                        stats["trim_latency_ms"] += (time.perf_counter() - trim_start) * 1000.0
                    if align_decode_fronts:
                        span_starts[:survivor_count] = [start - dead_prefix for start in span_starts[:survivor_count]]
            else:
                cache.reset()
                write_positions.fill_(-1)
                attention_mask.zero_()
                cache_position = prompt_len
                span_starts = [0] * max_batch_size

            self._profile_end(profile, "cache_management_overhead_ms", cache_start)
            if survivor_count and cache_position >= max_cache_len:
                raise self._continuous_cache_exhaustion_error(max_cache_len)
            admitted_tokens = self._continuous_prefill(
                module,
                StaticCache,
                cache,
                update,
                request_by_id,
                attention_mask,
                write_positions,
                cache_position,
                prompt_lengths,
                model_dtype,
                device,
                sampling,
                align_decode_fronts,
                profile,
                generation_config=prepared_generation_config,
            )
            if align_decode_fronts:
                for admitted, target_row in zip(update.admitted, update.admitted_slots):
                    span_starts[target_row] = cache_position - prompt_lengths[admitted.request_id]

            decoded_tokens = {}
            if survivor_count:
                survivor_ids = update.active_ids[:survivor_count]
                decode_input = torch.cat([next_tokens[request_id] for request_id in survivor_ids], dim=0)
                if cache_position >= max_cache_len:
                    raise self._continuous_cache_exhaustion_error(max_cache_len)
                write_positions[:survivor_count].fill_(cache_position)
                if align_decode_fronts:
                    position_ids = torch.tensor([logical_positions[request_id] for request_id in survivor_ids],
                                                dtype=torch.long,
                                                device=device).unsqueeze(1)
                else:
                    position_ids = attention_mask[:survivor_count, :cache_position].sum(dim=1, keepdim=True)
                attention_mask[:survivor_count, cache_position] = 1
                decode_start = self._profile_start(profile)
                output = self._call_model(
                    module,
                    decode_input,
                    attention_mask=attention_mask[:survivor_count],
                    past_key_values=cache,
                    use_cache=True,
                    cache_position=torch.tensor([cache_position], dtype=torch.long, device=device),
                    position_ids=position_ids,
                )
                self._profile_end(profile, "decode_forward_ms", decode_start, count="num_decode_forwards")
                decoded = self._continuous_next_tokens(
                    output.logits[:, -1, :],
                    survivor_ids,
                    request_by_id,
                    responses,
                    module,
                    select_next_tokens,
                    generation_config=prepared_generation_config,
                )
                stats["decode_steps"] += 1
                decoded_tokens = dict(zip(survivor_ids, decoded.split(1, dim=0)))
                for request_id in survivor_ids:
                    logical_positions[request_id] += 1

            next_tokens = decoded_tokens | admitted_tokens
            finished_ids = []
            for request_id in update.active_ids:
                token = next_tokens[request_id]
                responses[request_id].append(token)
                if self._is_eos(token):
                    finished_ids.append(request_id)

            if survivor_count:
                cache_position += 1
            stats["peak_cache_length"] = max(stats["peak_cache_length"], cache_position)
            scheduler_start = self._profile_start(profile)
            update = scheduler.advance(finished_ids)
            self._profile_end(profile, "scheduler_overhead_ms", scheduler_start)

        stats["cache_memory_bytes"] = self._continuous_cache_memory_bytes(cache, attention_mask, write_positions)
        generation_end = self._profile_start(profile)
        post_processing_start = generation_end
        output = self._build_continuous_batch(original_request, responses)
        post_processing_end = self._profile_end(profile, None, post_processing_start)
        if profile_accelerator is not None:
            profile_accelerator.synchronize()
            total_ms = (time.perf_counter() - profile_start) * 1000.0
            generated_tokens = sum(len(response) for response in responses.values())
            stats["end_to_end_ms"] = total_ms
            stats["tokens_per_second"] = generated_tokens / (total_ms / 1000.0) if total_ms > 0.0 else 0.0
        else:
            stats["end_to_end_ms"] = None
            stats["tokens_per_second"] = None
        stats.setdefault("trim_bytes_moved", 0)
        stats["trim_frequency"] = (stats["trim_count"] / stats["decode_steps"] if stats["decode_steps"] else 0.0)
        self._last_continuous_stats = stats
        if profile is not None:
            self._finish_continuous_profile(profile, original_request, responses, max_batch_size, prompt_len,
                                            generation_end, post_processing_end)
            self._last_profile["generation_strategy"] = ("bucketed" if self.adaptive_prefill else
                                                         "aligned" if align_decode_fronts else "equal_width")
        return output

    @torch.no_grad()
    def _generate_continuous_graph(self, original_request, requests, sampling, max_batch_size, *, prompt_lengths,
                                   generation_config, profile):
        """Run continuous decoding with a fixed-capacity graph.

        Scheduler slots stay attached to physical cache rows for their whole
        lifetime. Retired rows are masked until a new prompt is prefetched into
        them, so the captured decode always receives the same batch shape and
        static tensor addresses.
        """
        module = self.engine.module
        prompt_len = requests[0].prompt_ids.shape[1]
        self._validate_continuous_graph_options(prompt_len, sampling)
        if getattr(module, "_supports_cache_class", None) is False:
            raise ValueError("continuous batching requires a model with cache-class support; use the default "
                             "generate() path or upgrade transformers")
        if getattr(module.config, "_attn_implementation", None) == "flash_attention_2":
            raise ValueError("continuous graph capture does not support flash_attention_2")
        device = requests[0].prompt_ids.device

        from transformers import StaticCache
        from deepspeed.utils.static_cache import DeepSpeedStaticCache

        if self.enable_profiling and profile is None:
            profile = self._start_continuous_profile()
        profile_accelerator = profile["accelerator"] if profile is not None else None
        profile_start = profile["start"] if profile is not None else None
        minimum_cache_len = prompt_len + sampling.max_new_tokens
        max_cache_len = (self.continuous_cache_capacity
                         if self.continuous_cache_capacity is not None else minimum_cache_len)
        max_positions = getattr(module.config, "max_position_embeddings", None)
        if max_positions is not None and max_cache_len > max_positions:
            raise ValueError("continuous batching cache exceeds the model maximum position embeddings")
        model_dtype = next(module.parameters()).dtype
        select_next_tokens = self._token_selector(sampling)
        repetition_penalty = self._repetition_penalty(module)
        scheduler = ContinuousBatchScheduler(max_batch_size, sampling.max_new_tokens)
        request_by_id = {}
        responses = {}
        for request_id, request in enumerate(requests):
            scheduler.submit(ContinuousBatchRequest(request_id))
            request_by_id[request_id] = request
            responses[request_id] = []

        state = self._get_continuous_graph_state(module, max_batch_size, max_cache_len, device, model_dtype,
                                                 DeepSpeedStaticCache)
        cache = state.cache
        static_input = state.static_input
        static_attention = state.static_attention
        static_causal_attention = state.static_causal_attention
        static_position_ids = state.static_position_ids
        static_write_positions = state.static_write_positions
        captures_before = state.captures
        stats = {
            "cache_capacity": max_cache_len,
            "peak_cache_length": prompt_len,
            "trim_count": 0,
            "trimmed_columns": 0,
            "trim_latency_ms": 0.0,
            "trim_bytes_moved": 0,
            "decode_steps": 0,
            "graph_capture_ladder": list(state.ladder),
            "graph_captures": 0,
            "decode_bucket_steps": 0,
            "decode_padded_rows": 0,
            "decode_hole_rows": 0,
            "decode_bucket_widths": {},
        }

        slot_by_request = {}
        write_positions = {}
        next_tokens = {}
        update = scheduler.schedule()
        while update.active:
            if profile is not None:
                profile["active_batch_sizes"].append(len(update.active))

            for request_id in update.retired:
                static_attention[slot_by_request[request_id]].zero_()
                slot_by_request.pop(request_id, None)
                write_positions.pop(request_id, None)
                next_tokens.pop(request_id, None)

            free_slots = [slot for slot in range(max_batch_size) if slot not in slot_by_request.values()]
            admitted_ids = tuple(request.request_id for request in update.admitted)
            admitted_slots = []
            for request_id in admitted_ids:
                slot = free_slots.pop(0)
                slot_by_request[request_id] = slot
                write_positions[request_id] = prompt_len
                admitted_slots.append(slot)

            if admitted_ids:
                # A full-width admission that fits the token limit is already the optimal single bucket.
                bucket_prefill = self.adaptive_prefill and (
                    any(prompt_lengths[i] != prompt_len for i in admitted_ids) or
                    (self.prefill_max_tokens is not None and len(admitted_ids) * prompt_len > self.prefill_max_tokens))
                admitted_tokens = self._continuous_prefill(
                    module,
                    StaticCache,
                    cache,
                    update,
                    request_by_id,
                    static_attention,
                    static_write_positions,
                    prompt_len,
                    prompt_lengths,
                    model_dtype,
                    device,
                    sampling,
                    profile=profile,
                    align_decode_fronts=bucket_prefill,
                    target_slots=tuple(admitted_slots),
                    generation_config=generation_config,
                )
                next_tokens.update(admitted_tokens)
                self._check_continuous_state(state)
                # The eager prefill can re-allocate a parameter or buffer that the captured
                # buckets still read, so a changed signature drops their graphs on every rank.
                post_prefill_signature = self._graph_signature(module,
                                                               max_batch_size,
                                                               max_cache_len,
                                                               device,
                                                               model_dtype,
                                                               extra=(state.ladder, ))
                if self._group_needs_capture(state.signature != post_prefill_signature, module, device):
                    if any(bucket.graph is not None for bucket in state.decode.values()):
                        # A replay of the old graphs may still be in flight.
                        get_accelerator().synchronize()
                    state.signature = post_prefill_signature
                    # Each width is agreed and captured again on its next use; the cache keeps
                    # the KV this prefill wrote.
                    for bucket in state.decode.values():
                        bucket.graph = None
                        bucket.logits = None
                    state.capture_agreed.clear()

            decode_ids = tuple(request_id for request_id in update.active_ids if request_id not in admitted_ids)
            static_input.zero_()
            static_position_ids.zero_()
            # Captured replay always executes every physical row. Keep non-decoding
            # rows away from their prefetched prompt KV until they become active.
            static_write_positions.fill_(max_cache_len - 1)
            for request_id in decode_ids:
                slot = slot_by_request[request_id]
                position = write_positions[request_id]
                static_input[slot:slot + 1].copy_(next_tokens[request_id])
                static_position_ids[slot, 0] = static_attention[slot, :position].sum()
                static_attention[slot, position] = 1
                static_write_positions[slot] = position

            decoded_tokens = {}
            if decode_ids:
                self._update_static_causal_attention(static_attention, static_causal_attention)
                highest_row = max(slot_by_request[request_id] for request_id in decode_ids) + 1
                bucket = self._decode_bucket(state, highest_row)
                self._capture_bucket_if_needed(module, state, bucket, profile=profile)
                decode_start = self._profile_start(profile)
                decode_logits_all = self._run_bucket(module, cache, bucket, state.static_cache_position,
                                                     bucket.write_positions)
                self._profile_end(profile, "decode_forward_ms", decode_start, count="num_decode_forwards")
                decode_logits = torch.cat(
                    [decode_logits_all[slot_by_request[request_id], -1, :].unsqueeze(0) for request_id in decode_ids],
                    dim=0)
                decoded = self._continuous_next_tokens(
                    decode_logits,
                    decode_ids,
                    request_by_id,
                    responses,
                    module,
                    select_next_tokens,
                    generation_config=generation_config,
                )
                for request_id, token in zip(decode_ids, decoded.split(1, dim=0)):
                    decoded_tokens[request_id] = token
                    write_positions[request_id] += 1
                live_rows = len(decode_ids)
                stats["decode_steps"] += 1
                stats["decode_bucket_steps"] += 1
                stats["decode_padded_rows"] += bucket.width - live_rows
                # Slots retired below the highest occupied row pad the replay like ladder rounding
                # does; this reports them separately because only they could be compacted away.
                stats["decode_hole_rows"] += highest_row - live_rows
                stats["decode_bucket_widths"][bucket.width] = stats["decode_bucket_widths"].get(bucket.width, 0) + 1
                next_tokens.update(decoded_tokens)

            finished_ids = []
            for request_id in update.active_ids:
                token = next_tokens[request_id]
                responses[request_id].append(token)
                if self._is_eos(token):
                    finished_ids.append(request_id)

            scheduler_start = self._profile_start(profile)
            update = scheduler.advance(finished_ids)
            self._profile_end(profile, "scheduler_overhead_ms", scheduler_start)
            if write_positions:
                stats["peak_cache_length"] = max(stats["peak_cache_length"], max(write_positions.values()))

        # Measured after decoding, like the eager path: the KV layers are sized lazily by the first prefill.
        stats["cache_memory_bytes"] = self._continuous_cache_memory_bytes(cache, static_attention,
                                                                          static_write_positions)
        generation_end = self._profile_start(profile)
        output = self._build_continuous_batch(original_request, responses)
        post_processing_end = self._profile_end(profile, None, generation_end)
        if profile_accelerator is not None:
            profile_accelerator.synchronize()
            total_ms = (time.perf_counter() - profile_start) * 1000.0
            generated_tokens = sum(len(response) for response in responses.values())
            stats["end_to_end_ms"] = total_ms
            stats["tokens_per_second"] = generated_tokens / (total_ms / 1000.0) if total_ms > 0.0 else 0.0
        else:
            stats["end_to_end_ms"] = None
            stats["tokens_per_second"] = None
        stats["trim_frequency"] = 0.0
        stats["graph_captures"] = state.captures - captures_before
        # The cache layers are allocated lazily from the first forward, so the footprint is
        # measured after the loop, as on the eager path.
        stats["cache_memory_bytes"] = self._continuous_cache_memory_bytes(cache, static_attention,
                                                                          static_write_positions)
        self._last_continuous_stats = stats
        if profile is not None:
            self._finish_continuous_profile(profile, original_request, responses, max_batch_size, prompt_len,
                                            generation_end, post_processing_end)
            if self.adaptive_prefill:
                self._last_profile["generation_strategy"] = "bucketed_graph"
        return output

    def _validate_continuous_graph_options(self, prompt_len, sampling):
        if self.align_decode_fronts and not self.adaptive_prefill:
            raise ValueError("continuous graph capture does not support aligned decode fronts")
        if self.enable_cache_trimming:
            raise ValueError("continuous graph capture does not support cache trimming")
        if (self.continuous_cache_capacity is not None
                and self.continuous_cache_capacity < prompt_len + sampling.max_new_tokens):
            raise ValueError("continuous_cache_capacity must fit the prompt and all generated tokens")
        self._graph_capture_ladder(sampling.continuous_batch_size, self.graph_capture_batch_sizes)

    @staticmethod
    def _graph_capture_ladder(max_batch_size, configured=None):
        """Return the batch widths the graph path captures, smallest first.

        The loop buckets every step up to the nearest width in the ladder, so a sparse
        ladder means fewer captures and more padded rows, and a dense one means the
        opposite. ``max_batch_size`` is always included: a full physical batch has to be
        replayable for the step that drains every slot.
        """
        widths = {max_batch_size}
        if configured:
            for width in configured:
                if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
                    raise ValueError("graph_capture_batch_sizes must be positive integers")
                if width > max_batch_size:
                    raise ValueError("graph_capture_batch_sizes cannot exceed continuous_batch_size")
                widths.add(width)
        else:
            width = 1
            while width < max_batch_size:
                widths.add(width)
                width *= 2
        return tuple(sorted(widths))

    @staticmethod
    def _bucket_width(ladder, highest_row):
        """Smallest captured width that covers every row up to ``highest_row``.

        Vacant slots below ``highest_row`` are covered too, because bucket views start at
        row 0 and a replayed forward runs the rows in between.
        """
        for width in ladder:
            if width >= highest_row:
                return width
        raise ValueError(f"captured batch ladder {ladder} does not cover {highest_row} rows")

    def _get_continuous_graph_state(self, module, max_batch_size, max_cache_len, device, model_dtype, cache_type):
        ladder = self._graph_capture_ladder(max_batch_size, self.graph_capture_batch_sizes)
        signature = self._graph_signature(module, max_batch_size, max_cache_len, device, model_dtype, extra=(ladder, ))
        state = self._continuous_graph_state
        stale = state is None or state.signature != signature or not state.graphs_valid()
        if self._group_needs_capture(stale, module, device, check_refresh=True):
            # Free the stale cache and graph pool before allocating replacements. Every
            # capture group rebuilds when any of its ranks does, so the buckets the loop
            # captures below stay in step: a rank that kept its graphs while a peer
            # re-captured would replay a different number of collective forwards.
            self._continuous_graph_state = None
            state = None
            # Capture sizes the layers from the model's local KV tensors.
            cache = cache_type(module.config, max_cache_len=max_cache_len)
            static_input = torch.zeros((max_batch_size, 1), dtype=torch.long, device=device)
            static_attention = torch.zeros((max_batch_size, max_cache_len), dtype=torch.long, device=device)
            static_causal_attention = torch.zeros((max_batch_size, 1, 1, max_cache_len),
                                                  dtype=model_dtype,
                                                  device=device)
            static_position_ids = torch.zeros((max_batch_size, 1), dtype=torch.long, device=device)
            static_write_positions = torch.zeros(max_batch_size, dtype=torch.long, device=device)
            cache.set_write_position(static_write_positions)
            # Transformers uses cache_position to build the causal mask. Per-row
            # validity is represented by static_attention, so a fixed upper bound
            # lets one captured graph serve requests at different decode lengths.
            static_cache_position = torch.tensor([max_cache_len - 1], dtype=torch.long, device=device)

            state = _ContinuousGraphState(
                signature,
                ladder,
                cache,
                static_input,
                static_attention,
                static_causal_attention,
                static_position_ids,
                static_write_positions,
                static_cache_position,
            )
            self._continuous_graph_state = state

        state.cache.reset()
        state.static_input.zero_()
        state.static_attention.zero_()
        state.static_causal_attention.zero_()
        state.static_position_ids.zero_()
        state.static_write_positions.zero_()
        return state

    def _check_continuous_state(self, state):
        if state is not self._continuous_graph_state or not state.graphs_valid():
            raise RolloutInvalidatedError("segKI weights changed during graph generation. Retry the rollout.")

    def _decode_bucket(self, state, highest_row):
        """Return the decode bucket covering the rows that are decoding, allocating it if new.

        ``highest_row`` counts the rows up to the highest occupied slot, so the bucket's
        row-0 view also covers any vacant slot below it. Buckets are captured by the caller
        once its buffers hold the step it is about to run, so a capture is never asked to
        warm up on stale rows.
        """
        width = self._bucket_width(state.ladder, highest_row)
        bucket = state.decode.get(width)
        if bucket is None:
            bucket = _DecodeBucket(width, state.static_input[:width], state.static_causal_attention[:width],
                                   state.static_position_ids[:width], state.static_write_positions[:width])
            state.decode[width] = bucket
        return bucket

    def _capture_bucket_if_needed(self, module, state, bucket, profile=None):
        """Capture a bucket the first time the group needs its width, or after a prefill drops its graph.

        The decision is agreed over the capture groups because the capture's forwards hold
        their collectives. Both the set of widths already decided and the width the loop is
        using are the same on every rank, so no rank enters the rendezvous alone, and every
        rank applies the same answer -- including a rank that already holds the bucket's
        graph, whose redundant capture keeps the collective counts equal. Replays of an
        agreed width never rendezvous; the agreement is taken again only after a prefill
        re-allocates a tensor the graphs read and drops them.
        """
        capture_agreed = state.capture_agreed
        if bucket.width in capture_agreed:
            # Tracked replays already check validity under their submission lock.
            if bucket.graph is None:
                self._check_continuous_state(state)
            return bucket
        self._check_continuous_state(state)
        capture_agreed.add(bucket.width)
        needs_capture = bucket.graph is None and not bucket.disabled
        if not self._group_needs_capture(needs_capture, module, bucket.input_ids.device):
            return bucket
        capture_start = self._profile_start(profile)
        captured = self._capture_bucket(module, state, bucket)
        self._check_continuous_state(state)
        self._profile_end(profile, "graph_capture_ms", capture_start, count="num_graph_captures" if captured else None)
        return bucket

    def _capture_bucket(self, module, state, bucket):
        """Capture one bucket's forward, falling back to eager forwards if capture fails.

        The capture runs the model for real during its warmup, with the buffers the next
        replay will use, so it must be called only once the caller has filled them. Returns
        whether a graph was produced; an attempt that fails inside a capture group raises
        instead, and without one it marks the bucket for eager forwards.
        """
        cache = state.cache
        write_position = bucket.write_positions
        cache_position = state.static_cache_position
        try:
            cache.set_write_position(write_position)
            bucket.graph, bucket.logits = self._capture_on_all_ranks(
                module,
                lambda: self._capture_continuous_graph(module, cache, bucket.input_ids, bucket.causal_attention,
                                                       write_position, cache_position, bucket.position_ids,
                                                       self._last_logits_kwargs(module)),
                bucket.input_ids.device,
            )
            state.captures += 1
            return True
        except Exception as error:
            if self._capture_groups(module):
                # The capture already ran some of its collective forwards here, so its peers
                # are mid-capture too and an eager fallback would leave the groups'
                # collectives unpaired. Failing the rollout is the only safe exit.
                raise RuntimeError(
                    f"graph capture failed for batch width {bucket.width} on a rank inside a tensor-parallel "
                    f"group ({error}); running this forward eagerly would desynchronize the group. Disable graph "
                    f"capture (use_graph_capture=False) to run without it.") from error
            # A graph is an optimization: where no capture group shares the forward, a
            # failed capture must not fail the rollout.
            bucket.graph = None
            bucket.disabled = True
            logger.warning(
                "Rollout graph capture failed for batch width %s (%s); this bucket will run eagerly "
                "for the rest of the rollout.", bucket.width, error)
            return False

    def _run_bucket(self, module, cache, bucket, cache_position, write_position):
        """Replay a bucket's captured forward, or run the same buffers eagerly without a graph."""
        if bucket.graph is not None:
            segki_replay(bucket.graph, get_accelerator())
            return bucket.logits
        # The eager fallback reads the same static buffers, so it stays token-identical
        # to a replay; only the launch overhead differs.
        cache.set_write_position(write_position)
        output = self._call_model(
            module,
            bucket.input_ids,
            attention_mask=bucket.causal_attention,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_position,
            position_ids=bucket.position_ids,
            **self._last_logits_kwargs(module),
        )
        return output.logits

    def _graph_signature(self, module, max_batch_size, max_cache_len, device, model_dtype, extra=()):
        device_index = device.index
        if device_index is None and device.type == get_accelerator().device_name():
            # torch.device("cuda") and torch.device("cuda", 0) name the same device.
            device_index = get_accelerator().current_device()
        # Replay keeps the kernels of the mode it was captured in, e.g. dropout,
        # and of the autocast precision active at capture.
        autocast_enabled = _is_autocast_enabled(device.type)
        autocast_dtype = _get_autocast_dtype(device.type) if autocast_enabled else None
        # A peer rollout can install kernels on this model. Track model-local
        # changes here. Shared backends separately retire their dependent graphs.
        from deepspeed.module_inject.segment_ki import segki_graph_bindings
        module_modes, bindings, has_cache = segki_graph_bindings(module)
        segki_generation = getattr(module, "_ki_refresh_generation", 0) if has_cache else None
        # Only a derived weight depends on its original storage owner. Lazy
        # views can change how even a stateless kernel reads the same address.
        track_views = self.use_segki or bool(bindings) or has_cache
        tensor_signature = tuple((tensor.data_ptr(), tensor.device, tensor.dtype, tuple(tensor.shape), tensor.stride(),
                                  StorageWeakRef(tensor.untyped_storage()) if has_cache else None,
                                  (tensor.is_neg(), tensor.is_conj()) if track_views else None)
                                 for tensor in itertools.chain(module.parameters(), module.buffers()))
        # Persistent buffers made under inference mode cannot be updated in place outside it, and
        # decode replays the attention implementation (and its mask format) chosen at capture.
        inference_mode = torch.is_inference_mode_enabled()
        attn_implementation = getattr(getattr(module, "config", None), "_attn_implementation", None)
        return (id(module), module.training, autocast_enabled, autocast_dtype, device.type, device_index, model_dtype,
                max_batch_size, max_cache_len, segki_generation, inference_mode, attn_implementation, module_modes,
                bindings, tensor_signature) + tuple(extra)

    def _capture_groups(self, module=None):
        """The tensor-parallel groups whose collectives a decode forward runs."""
        capture_groups = []
        if self._tensor_parallel_size() > 1:
            from deepspeed.utils import groups
            capture_groups.append(groups.get_tensor_model_parallel_group())
        # DeepSpeedHybridEngine with inference_tp_size > 1 shards the inference
        # containers over its own mp_group, separate from the AutoTP group.
        from deepspeed.runtime.hybrid_engine import DeepSpeedHybridEngine
        mp_group = getattr(self.engine, "mp_group", None) if isinstance(self.engine, DeepSpeedHybridEngine) else None
        if mp_group is not None and mp_group not in capture_groups and dist.get_world_size(group=mp_group) > 1:
            capture_groups.append(mp_group)
        # segKI's lm_head all-gathers its vocabulary slices over the model's own
        # tensor-parallel group, which AutoTP need not have created.
        lm_head_group = getattr(getattr(module, "lm_head", None), "_ki_tp_group", None)
        if lm_head_group is not None and lm_head_group not in capture_groups:
            capture_groups.append(lm_head_group)
        return capture_groups

    def _check_eager_refresh(self, module, device):
        # Eager forwards have no capture decision to carry a pending refresh.
        if dist.is_initialized() or segki_refresh_pending(module):
            self._group_needs_capture(False, module, device, check_refresh=True)

    def _group_needs_capture(self, local_needs_capture, module=None, device=None, *, check_refresh=False):
        """Return whether any rank of the decode forward's process groups must capture again.

        Capture runs forwards that hold collectives, so a rank whose own state changed must
        not capture while its peers replay, and the group's maximum puts every rank on the
        same path. ``device`` is the device the rendezvous flag is reduced on; it must match
        the groups' backend, so the capture path passes the model device.
        """
        # A deferred refresh takes precedence over recapture. Reuse the
        # prefill rendezvous so no rank starts decoding an older version.
        pending = check_refresh and segki_refresh_pending(module)
        decision = 2 if pending else int(local_needs_capture)
        capture_groups = self._capture_groups(module)
        if check_refresh and dist.is_initialized():
            # Eager ZeRO-3 forwards also gather parameters. A local veto
            # must reach that group before any peer starts its first gather.
            zero = self._zero3_work_remaining()
            if zero is not None and zero.process_group not in capture_groups:
                capture_groups.append(zero.process_group)
        if capture_groups:
            if device is None:
                device = get_accelerator().current_device_name()
            decision = _agree_on_forward(decision, capture_groups, device)
        if decision == 2:
            raise RolloutInvalidatedError("Derived weights are not ready. Retry after a successful refresh.")
        return bool(decision)

    def _capture_on_all_ranks(self, module, capture, device=None):
        """Run ``capture``, failing it on every rank of the capture groups if it failed on any.

        Capture records collectives instead of running them, so a rank whose
        capture raised still meets its peers here; otherwise the peers would keep
        a graph whose replay waits on a rank that has none. A failure in the eager
        warmup is not caught, because its peers are then blocked in its collectives.
        """
        error = result = None
        try:
            result = capture()
        except _GraphCaptureFailed as e:
            error = e.__cause__
        failed_anywhere = self._group_needs_capture(error is not None, module, device)
        if error is not None:
            raise error
        if failed_anywhere:
            raise RuntimeError("decode graph capture failed on a peer rank; see that rank's error")
        return result

    @staticmethod
    def _update_static_causal_attention(static_attention, static_causal_attention):
        static_causal_attention.copy_(static_attention[:, None, None, :])
        static_causal_attention.neg_().add_(1).mul_(torch.finfo(static_causal_attention.dtype).min)

    @staticmethod
    def _capture_continuous_graph(module,
                                  cache,
                                  static_input,
                                  static_attention,
                                  static_write_positions,
                                  static_cache_position,
                                  static_position_ids,
                                  logits_kwargs=None):
        """Capture one fixed-capacity decode forward and return its graph and static logits."""
        logits_kwargs = logits_kwargs or {}
        accelerator = get_accelerator()
        saved_pre = dict(module._forward_pre_hooks)
        saved_post = dict(module._forward_hooks)
        module._forward_pre_hooks.clear()
        module._forward_hooks.clear()
        try:
            if not all(layer.is_initialized for layer in cache.layers):
                # Allocate uninitialized KV layers on the current stream, not the warmup stream.
                module(
                    static_input,
                    attention_mask=static_attention,
                    past_key_values=cache,
                    use_cache=True,
                    cache_position=static_cache_position,
                    position_ids=static_position_ids,
                )
            with _disable_autocast_weight_cache():
                warmup_stream = accelerator.Stream()
                warmup_stream.wait_stream(accelerator.current_stream())
                with accelerator.stream(warmup_stream):
                    for _ in range(3):
                        module(
                            static_input,
                            attention_mask=static_attention,
                            past_key_values=cache,
                            use_cache=True,
                            cache_position=static_cache_position,
                            position_ids=static_position_ids,
                            **logits_kwargs,
                        )
                accelerator.current_stream().wait_stream(warmup_stream)
                try:
                    with segki_capture(module, accelerator) as graph:
                        output = module(
                            static_input,
                            attention_mask=static_attention,
                            past_key_values=cache,
                            use_cache=True,
                            cache_position=static_cache_position,
                            position_ids=static_position_ids,
                            **logits_kwargs,
                        )
                except Exception as e:
                    raise _GraphCaptureFailed() from e
        finally:
            module._forward_pre_hooks.update(saved_pre)
            module._forward_hooks.update(saved_post)
        return graph, output.logits

    @staticmethod
    def _continuous_cache_exhaustion_error(max_cache_len):
        return ValueError(
            f"continuous batching cache capacity ({max_cache_len}) exhausted before active requests retired; "
            "increase HybridEngineRolloutConfig.continuous_cache_capacity or enable cache trimming with "
            "HybridEngineRolloutConfig(enable_cache_trimming=True)")

    @staticmethod
    def _estimate_continuous_cache_len(prompt_len, max_new_tokens, max_batch_size):
        """Estimate the largest cache span before the scheduler becomes empty."""
        pending = list(max_new_tokens)
        active = []
        max_cache_len = prompt_len
        busy_span = 0

        while active or pending:
            if not active:
                active = pending[:max_batch_size]
                pending = pending[max_batch_size:]
                busy_span = 0

            busy_span += 1
            max_cache_len = max(max_cache_len, prompt_len + busy_span)
            survivors = [remaining - 1 for remaining in active if remaining > 1]
            free_slots = max_batch_size - len(survivors)
            admitted = pending[:free_slots]
            pending = pending[free_slots:]

            if survivors:
                active = survivors + admitted
                continue

            if admitted:
                active = admitted
                # All previous rows retired, so the implementation resets the cache
                # before prefilling the newly admitted requests.
                busy_span = 0
            else:
                active = []

        return max_cache_len

    def _validate_continuous_inputs(self, request, sampling, max_batch_size):
        if request.prompt_ids.shape[0] == 0:
            raise ValueError("continuous batching requires at least one request")
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if self.use_shared_prefill:
            raise ValueError("continuous batching does not support shared prompt prefill")
        # Hybrid models: GDN layers keep per-row conv/recurrent state that
        # the continuous-batching cache does not yet scatter or compact, so
        # a run would crash on an unbound pass-through slot mid-decode. Fail
        # with a clear message up front instead.
        config = getattr(self.engine.module, "config", None)
        text_config = getattr(config, "text_config", config)
        if "linear_attention" in (getattr(text_config, "layer_types", None) or []):
            raise ValueError("continuous batching does not yet support hybrid models with linear-attention layers")

        if sampling.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if self.adaptive_prefill and sampling.temperature > 0:
            raise ValueError("adaptive prefill currently supports greedy decoding only")
        if sampling.n_samples_per_prompt != 1:
            raise ValueError("continuous batching currently supports one sample per prompt")
        # Rollout masks contain 0/1; validate and read all lengths in one device-to-host transfer.
        # Count like the boolean token selection; a low-precision sum would round long prompts.
        lengths = request.prompt_attention_mask.count_nonzero(dim=1).tolist()
        if any(length <= 0 for length in lengths):
            raise ValueError("continuous batching requires at least one prompt token per request")
        return lengths

    @staticmethod
    def _continuous_dead_prefix(attention_mask, active_count):
        if active_count == 0:
            return 0
        occupied = attention_mask[:active_count].any(dim=0)
        if not occupied.any():
            return 0
        return int(occupied.to(dtype=torch.int32).argmax().item())

    def _continuous_prefill(self,
                            module,
                            static_cache_type,
                            cache,
                            update,
                            request_by_id,
                            attention_mask,
                            write_positions,
                            cache_position,
                            prompt_lengths,
                            model_dtype,
                            device,
                            sampling,
                            align_decode_fronts=False,
                            profile=None,
                            target_slots=None,
                            generation_config=None):
        if not update.admitted:
            return {}

        if target_slots is None:
            target_slots = update.admitted_slots
        if len(target_slots) != len(update.admitted):
            raise ValueError("continuous prefill needs one target slot per admitted request")
        if not align_decode_fronts:
            admitted_ids = tuple(request.request_id for request in update.admitted)
            prompt_ids = torch.cat([request_by_id[request_id].prompt_ids for request_id in admitted_ids], dim=0)
            prompt_attention = torch.cat(
                [request_by_id[request_id].prompt_attention_mask for request_id in admitted_ids], dim=0)
            prompt_len = prompt_ids.shape[1]
            prefill_start = self._profile_start(profile)
            prefill_tokens, prefill_cache = self._continuous_prefill_cache(
                module,
                static_cache_type,
                prompt_ids,
                prompt_attention,
                model_dtype,
                device,
                sampling,
                generation_config=generation_config,
            )
            self._profile_end(profile, "prefill_forward_ms", prefill_start, count="num_prefill_forwards")
            cache_copy_start = self._profile_start(profile)
            cache_start = cache_position - prompt_len
            if cache_start < 0:
                raise ValueError("continuous batching prompt does not fit behind the decode front")
            for layer_idx in range(self._cache_layer_count(prefill_cache)):
                prefill_keys, prefill_values = self._cache_layer_tensors(prefill_cache, layer_idx)
                target_layer = self._continuous_cache_layer(cache, layer_idx, prefill_keys, prefill_values,
                                                            attention_mask.shape[0])
                for source_row, target_row in enumerate(target_slots):
                    target_layer.keys[target_row, :, cache_start:cache_position].copy_(prefill_keys[source_row])
                    target_layer.values[target_row, :, cache_start:cache_position].copy_(prefill_values[source_row])
            for source_row, target_row in enumerate(target_slots):
                attention_mask[target_row, cache_start:cache_position].copy_(prompt_attention[source_row])
                write_positions[target_row] = cache_position
            self._profile_end(profile, "cache_management_overhead_ms", cache_copy_start)
            return dict(zip(admitted_ids, prefill_tokens.split(1, dim=0)))

        admitted_tokens = {}
        admitted = list(zip(update.admitted, target_slots))
        if self.adaptive_prefill:
            lengths = [prompt_lengths[item.request_id] for item, _ in admitted]
            buckets, _ = plan_prefill_buckets(lengths, self._prefill_cost_function(module), self.prefill_max_tokens)
        else:
            buckets = tuple((row, ) for row in range(len(admitted)))
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        for bucket in buckets:
            width = max(prompt_lengths[admitted[row][0].request_id] for row in bucket)
            prompt_ids = torch.full((len(bucket), width), pad_token_id, dtype=torch.long, device=device)
            prompt_attention = torch.zeros_like(prompt_ids)
            prompt_requests = {}
            for source_row, row in enumerate(bucket):
                item, _ = admitted[row]
                request = request_by_id[item.request_id]
                length = prompt_lengths[item.request_id]
                prompt_ids[source_row, -length:] = request.prompt_ids[0, request.prompt_attention_mask[0].bool()]
                prompt_attention[source_row, -length:] = 1
                prompt_requests[source_row] = request
            prefill_start = self._profile_start(profile)
            prefill_tokens, prefill_cache = self._continuous_prefill_cache(module,
                                                                           static_cache_type,
                                                                           prompt_ids,
                                                                           prompt_attention,
                                                                           model_dtype,
                                                                           device,
                                                                           sampling,
                                                                           prompt_requests=prompt_requests,
                                                                           generation_config=generation_config)
            self._profile_end(profile, "prefill_forward_ms", prefill_start, count="num_prefill_forwards")
            cache_copy_start = self._profile_start(profile)
            for source_row, row in enumerate(bucket):
                item, target_row = admitted[row]
                length = prompt_lengths[item.request_id]
                cache_start = cache_position - length
                if cache_start < 0:
                    raise ValueError("continuous batching prompt does not fit behind the decode front")
                admitted_tokens[item.request_id] = prefill_tokens[source_row:source_row + 1]
                for layer_idx in range(self._cache_layer_count(prefill_cache)):
                    keys, values = self._cache_layer_tensors(prefill_cache, layer_idx)
                    target_layer = self._continuous_cache_layer(cache, layer_idx, keys, values,
                                                                attention_mask.shape[0])
                    target_layer.keys[target_row, :, cache_start:cache_position].copy_(keys[source_row, :, -length:])
                    target_layer.values[target_row, :, cache_start:cache_position].copy_(values[source_row, :,
                                                                                                -length:])
                attention_mask[target_row, cache_start:cache_position].fill_(1)
                write_positions[target_row] = cache_position
            self._profile_end(profile, "cache_management_overhead_ms", cache_copy_start)
        return admitted_tokens

    @staticmethod
    def _continuous_cache_memory_bytes(cache, attention_mask, write_positions):
        # Eager and graph decoding report the same quantity: the KV cache plus the per-row metadata that
        # tracks it. Graph-only staging buffers are not counted.
        return cache.memory_bytes() + attention_mask.nbytes + write_positions.nbytes

    @staticmethod
    def _continuous_cache_layer(cache, layer_idx, prefill_keys, prefill_values, max_batch_size):
        layer = cache.layers[layer_idx]
        if not layer.is_initialized:
            layer.lazy_initialization(prefill_keys, prefill_values, max_batch_size=max_batch_size)
        return layer

    def _prefill_cost_function(self, module):
        """Read model geometry once; DP candidates use only scalar arithmetic."""
        config = getattr(module.config, "text_config", module.config)
        layers = getattr(config, "num_hidden_layers", 1)
        heads = getattr(config, "num_attention_heads", 1)
        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
            head_dim = getattr(config, "hidden_size", heads) // heads
        kv_heads = getattr(config, "num_key_value_heads", None) or heads
        attention_cost = self.prefill_attention_cost_ms * 4 * layers * heads * head_dim / 1e9
        element_size = next(module.parameters()).element_size()
        kv_cost = self.prefill_kv_cost_ms * 2 * layers * kv_heads * head_dim * element_size / (1024 * 1024)

        def cost(count, width, include_kv=True):
            tokens = count * width
            return self.prefill_fixed_cost_ms + tokens * (self.prefill_token_cost_ms + attention_cost * width +
                                                          (kv_cost if include_kv else 0))

        return cost

    def _start_continuous_profile(self):
        accelerator = get_accelerator()
        accelerator.synchronize()
        return {
            "accelerator": accelerator,
            "start": time.perf_counter(),
            "prefill_forward_ms": 0.0,
            "decode_forward_ms": 0.0,
            "graph_capture_ms": 0.0,
            "scheduler_overhead_ms": 0.0,
            "cache_management_overhead_ms": 0.0,
            "num_prefill_forwards": 0,
            "num_decode_forwards": 0,
            "num_graph_captures": 0,
            "active_batch_sizes": [],
        }

    @staticmethod
    def _profile_start(profile):
        if profile is None:
            return None
        profile["accelerator"].synchronize()
        return time.perf_counter()

    @staticmethod
    def _profile_end(profile, field, start, count=None):
        if profile is None or start is None:
            return None
        profile["accelerator"].synchronize()
        end = time.perf_counter()
        if field is not None:
            profile[field] += (end - start) * 1000.0
        if count is not None:
            profile[count] += 1
        return end

    def _finish_continuous_profile(self, profile, request, responses, max_batch_size, prompt_len, generation_end,
                                   post_processing_end):
        total_ms = (post_processing_end - profile["start"]) * 1000.0
        generation_ms = (generation_end - profile["start"]) * 1000.0
        prefill_ms = profile["prefill_forward_ms"]
        decode_ms = profile["decode_forward_ms"]
        response_lengths = [len(response) for response in responses.values()]
        num_generated_tokens = sum(response_lengths)
        self._last_profile = {
            "prompt_expansion_ms": 0.0,
            "generation_ms": generation_ms,
            "prefill_forward_ms": prefill_ms,
            "decode_forward_ms": decode_ms,
            "generation_overhead_ms": max(0.0, generation_ms - prefill_ms - decode_ms),
            "num_prefill_forwards": profile["num_prefill_forwards"],
            "num_decode_forwards": profile["num_decode_forwards"],
            "graph_capture_ms": profile["graph_capture_ms"],
            "num_graph_captures": profile["num_graph_captures"],
            "scheduler_overhead_ms": profile["scheduler_overhead_ms"],
            "cache_management_overhead_ms": profile["cache_management_overhead_ms"],
            "post_processing_ms": (post_processing_end - generation_end) * 1000.0,
            "total_ms": total_ms,
            "num_generated_tokens": num_generated_tokens,
            "tokens_per_second": num_generated_tokens / (total_ms / 1000.0) if total_ms > 0.0 else 0.0,
            "batch_size": request.prompt_ids.shape[0],
            "num_samples_per_prompt": 1,
            "prompt_length": prompt_len,
            "response_length": max(response_lengths, default=0),
            "active_batch_size": max(profile["active_batch_sizes"], default=0),
            "continuous_batch_size": max_batch_size,
        }

    def _continuous_prefill_cache(self,
                                  module,
                                  static_cache_type,
                                  prompt_ids,
                                  prompt_attention,
                                  model_dtype,
                                  device,
                                  sampling,
                                  prompt_requests=None,
                                  generation_config=None):
        position_ids = self._prefill_position_ids(prompt_attention)
        if getattr(module, "_supports_cache_class", None) is None:
            pad_token_id = self.tokenizer.pad_token_id
            if pad_token_id is None:
                pad_token_id = self.tokenizer.eos_token_id
            prefill_output = module.generate(
                prompt_ids,
                attention_mask=prompt_attention,
                position_ids=position_ids,
                max_new_tokens=1,
                eos_token_id=None,
                pad_token_id=pad_token_id,
                return_dict_in_generate=True,
                **self._hf_sampling_kwargs(sampling),
                **({
                    "output_logits": True
                } if self.adaptive_prefill else {}),
            )
            prefill_cache = prefill_output.past_key_values
            if not self.adaptive_prefill:
                return prefill_output.sequences[:, -1:], prefill_cache
            logits = prefill_output.logits[-1]
        else:
            prompt_len = prompt_ids.shape[1]
            prefill_cache = self._create_prefill_cache(static_cache_type, module.config, prompt_ids.shape[0],
                                                       prompt_len, device, model_dtype)
            prefill_output = self._call_model(
                module,
                prompt_ids,
                attention_mask=prompt_attention,
                past_key_values=prefill_cache,
                use_cache=True,
                cache_position=torch.arange(prompt_len, device=device),
                position_ids=position_ids,
                **self._last_logits_kwargs(module),
            )
            logits = prefill_output.logits[:, -1, :]
        request_ids = range(prompt_ids.shape[0])
        if prompt_requests is None:
            prompt_requests = {
                row: RolloutRequest(prompt_ids[row:row + 1], prompt_attention[row:row + 1])
                for row in request_ids
            }
        # Trimming model input must not trim HF's repetition-penalty history.
        next_tokens = self._continuous_next_tokens(logits,
                                                   request_ids,
                                                   prompt_requests,
                                                   dict.fromkeys(request_ids, ()),
                                                   module,
                                                   self._token_selector(sampling),
                                                   generation_config=generation_config)
        return next_tokens, prefill_cache

    @staticmethod
    def _repetition_penalty(module, generation_config=None):
        if generation_config is None:
            generation_config = getattr(module, "generation_config", None)
        repetition_penalty = getattr(generation_config, "repetition_penalty", 1.0)
        return 1.0 if repetition_penalty is None else repetition_penalty

    @staticmethod
    @lru_cache(maxsize=1)
    def _repetition_penalty_ignores_padding():
        from transformers import RepetitionPenaltyLogitsProcessor

        # HF introduced per-row ignore lengths together with padding-aware generation.
        try:
            RepetitionPenaltyLogitsProcessor(1.0, prompt_ignore_length=torch.zeros(1, dtype=torch.long, device="cpu"))
        except (TypeError, ValueError):
            return False
        return True

    @classmethod
    def _apply_repetition_penalty(cls, logits, input_ids, repetition_penalty, prompt_attention_mask=None):
        """Penalize the tokens of ``input_ids`` in last-position ``logits``, without changing ``logits``.

        generate() applies the penalty in float32, before the sampling warpers, so it shapes the sampled distribution.
        """
        if repetition_penalty == 1.0:
            return logits
        logits = logits.float()
        if prompt_attention_mask is not None and cls._repetition_penalty_ignores_padding():
            from transformers import RepetitionPenaltyLogitsProcessor

            padding_lengths = prompt_attention_mask.ne(0).int().argmax(dim=1)
            return RepetitionPenaltyLogitsProcessor(repetition_penalty,
                                                    prompt_ignore_length=padding_lengths)(input_ids, logits)
        scores = logits.gather(1, input_ids)
        scores = torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty)
        return logits.scatter(1, input_ids, scores)

    @classmethod
    def _continuous_next_tokens(cls,
                                logits,
                                request_ids,
                                request_by_id,
                                responses,
                                module,
                                select_next_tokens,
                                generation_config=None):
        repetition_penalty = cls._repetition_penalty(module, generation_config)
        if repetition_penalty != 1.0:
            logits = torch.cat([
                cls._apply_repetition_penalty(
                    logits[row:row + 1],
                    torch.cat((request_by_id[request_id].prompt_ids, *responses[request_id]), dim=1),
                    repetition_penalty,
                    request_by_id[request_id].prompt_attention_mask,
                ) for row, request_id in enumerate(request_ids)
            ],
                               dim=0)
        return select_next_tokens(logits)

    @staticmethod
    def _prefill_position_ids(attention_mask):
        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        return position_ids.masked_fill(attention_mask == 0, 1)

    def _eos_token_ids(self):
        """Every id that ends a response: the tokenizer's EOS id, then those in the model's generation config.

        A negative id is no token, and generate() would stop on none of the ids if the list held one.
        """
        generation_config = getattr(self.engine.module, "generation_config", None)
        eos_token_ids = []
        for eos in (self.tokenizer.eos_token_id, getattr(generation_config, "eos_token_id", None)):
            for token in eos if isinstance(eos, (list, tuple)) else [eos]:
                if isinstance(token, int) and token >= 0 and token not in eos_token_ids:
                    eos_token_ids.append(token)
        return eos_token_ids

    def _is_eos(self, token):
        eos_token_ids = self._eos_token_ids()
        if not eos_token_ids:
            return False
        eos_ids = torch.tensor(eos_token_ids, dtype=token.dtype, device=token.device)
        return bool(torch.isin(token, eos_ids).any().item())

    @staticmethod
    def _last_logits_kwargs(module):
        """Ask models that support it for last-position logits only, since prefill samples just one token."""
        # Without this the prefill materializes [batch, prompt_len, vocab] logits, the largest activation of the
        # rollout. Models that do not declare the argument may forward unknown kwargs to submodules, so skip them.
        # Transformers 4.45-4.48 name the argument num_logits_to_keep.
        parameters = signature(module.forward).parameters
        for name in ("logits_to_keep", "num_logits_to_keep"):
            if name in parameters:
                return {name: 1}
        return {}

    @staticmethod
    def _call_model(module, input_ids, **kwargs):
        """Call models with only the cache arguments their HF version accepts."""
        parameters = signature(module.forward).parameters
        accepts_kwargs = any(parameter.kind == parameter.VAR_KEYWORD for parameter in parameters.values())
        if not accepts_kwargs:
            kwargs = {name: value for name, value in kwargs.items() if name in parameters}
        return module(input_ids, **kwargs)

    @classmethod
    def _create_prefill_cache(cls, static_cache_type, config, batch_size, max_cache_len, device, dtype):
        """Cache for a single prefill forward whose KV is then copied into the decode cache.

        Under autocast, keys and values can come out in different dtypes (rotary embeddings promote
        bf16 key projections to fp32), which HF StaticCache rejects. DeepSpeedStaticCache accepts them,
        but models every layer as full attention, so sliding-window and linear-attention models keep
        HF StaticCache.
        """
        text_config = getattr(config, "text_config", config)
        layer_types = getattr(text_config, "layer_types", None) or []
        full_attention_only = (getattr(text_config, "sliding_window", None) is None
                               and all(layer_type == "full_attention" for layer_type in layer_types))
        if not full_attention_only:
            return cls._create_static_cache(static_cache_type, config, batch_size, max_cache_len, device, dtype)

        from deepspeed.utils.static_cache import DeepSpeedStaticCache

        # Sized lazily from the prefill keys, as AutoTP shards KV heads.
        return DeepSpeedStaticCache(config, max_cache_len=max_cache_len)

    @staticmethod
    def _create_static_cache(static_cache_type, config, batch_size, max_cache_len, device, dtype):
        """Construct StaticCache across Transformers' batch-size API variants."""
        cache_config = config
        if not hasattr(config, "num_key_value_heads") or config.num_key_value_heads is None:
            cache_config = copy(config)
            cache_config.num_key_value_heads = getattr(config, "num_attention_heads", 1)
        common_kwargs = {
            "config": cache_config,
            "max_cache_len": max_cache_len,
            "device": device,
            "dtype": dtype,
        }
        parameters = signature(static_cache_type).parameters
        if "batch_size" in parameters:
            common_kwargs["batch_size"] = batch_size
        elif "max_batch_size" in parameters:
            common_kwargs["max_batch_size"] = batch_size
        return static_cache_type(**common_kwargs)

    @staticmethod
    def _cache_layer_count(cache):
        if hasattr(cache, "layers"):
            return len(cache.layers)
        return len(cache.key_cache)

    @staticmethod
    def _cache_layer_tensors(cache, layer_idx):
        if hasattr(cache, "layers"):
            layer = cache.layers[layer_idx]
            return layer.keys, layer.values
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]

    def _build_continuous_batch(self, request, responses):
        response_ids = [torch.cat(responses[index], dim=1) for index in range(request.prompt_ids.shape[0])]
        max_response_len = max(response.shape[1] for response in response_ids)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("The tokenizer must define pad_token_id or eos_token_id")
        input_rows = []
        attention_rows = []
        for index, response in enumerate(response_ids):
            padding = max_response_len - response.shape[1]
            if padding:
                response_padding = torch.full((1, padding), pad_token_id, dtype=response.dtype, device=response.device)
                attention_padding = torch.zeros((1, padding),
                                                dtype=request.prompt_attention_mask.dtype,
                                                device=response.device)
                response = torch.cat((response, response_padding), dim=1)
            else:
                attention_padding = torch.empty((1, 0),
                                                dtype=request.prompt_attention_mask.dtype,
                                                device=response.device)
            input_rows.append(torch.cat((request.prompt_ids[index:index + 1], response), dim=1))
            response_attention = torch.ones((1, response_ids[index].shape[1]),
                                            dtype=request.prompt_attention_mask.dtype,
                                            device=response.device)
            attention_rows.append(
                torch.cat((request.prompt_attention_mask[index:index + 1], response_attention, attention_padding),
                          dim=1))

        input_ids = torch.cat(input_rows, dim=0)
        attention_mask = torch.cat(attention_rows, dim=0)
        response_start = request.prompt_ids.shape[1]
        return RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            response_start_idx=torch.full((request.prompt_ids.shape[0], ),
                                          response_start,
                                          dtype=torch.long,
                                          device=input_ids.device),
        )

    def _zero3_partitioned(self):
        """Whether this engine partitions weights across ranks (ZeRO-3).

        A captured graph keeps the parameter buffers that were gathered at
        capture time, while ZeRO-3 gathers fresh buffers per forward, so replaying
        it reads stale weights. The eager batched path synchronizes ZeRO-3 via
        ``_zero3_work_remaining()``, so it is the fallback for batched generation.
        """
        is_zero3 = getattr(self.engine, "zero_optimization_partition_weights", None)
        return bool(callable(is_zero3) and is_zero3())

    def _zero3_work_remaining(self):
        """Return a rendezvous over the group used for ZeRO-3 parameter gathers."""
        is_zero3 = getattr(self.engine, "zero_optimization_partition_weights", None)
        if not callable(is_zero3) or not is_zero3():
            return None

        process_group = None
        if dist.is_initialized():
            optimizer = getattr(self.engine, "optimizer", None)
            process_group = getattr(optimizer, "dp_process_group", None)
            if process_group is None:
                raise RuntimeError("ZeRO-3 synchronized rollout requires optimizer.dp_process_group")
        return GlobalWorkRemaining(process_group)

    def get_last_profile(self):
        """Return the most recent profiling snapshot for this rollout instance."""
        return self._last_profile

    def get_last_continuous_stats(self):
        """Return cache and throughput statistics from the most recent continuous rollout."""
        return self._last_continuous_stats

    def _register_shared_prefill_hooks(self, module, batch_size, repeats):
        state = {"pending": True, "reduced": False}

        def reduce_prompt_batch(_module, args, kwargs):
            input_ids = kwargs.get("input_ids")
            if not state["pending"]:
                return args, kwargs
            if input_ids is None:
                raise RuntimeError("Shared prefill requires input_ids as a keyword argument")
            expected_batch_size = batch_size * repeats
            if input_ids.shape[0] != expected_batch_size:
                raise RuntimeError("Shared prefill input batch does not match the expanded rollout batch")
            if input_ids.shape[1] <= 1:
                raise RuntimeError("Shared prefill requires a prompt with more than one token")
            kwargs = dict(kwargs)
            kwargs["input_ids"] = input_ids[::repeats]
            for name in ("attention_mask", "position_ids", "token_type_ids"):
                value = kwargs.get(name)
                if isinstance(value, torch.Tensor) and value.shape[0] == expected_batch_size:
                    kwargs[name] = value[::repeats]
            state["reduced"] = True
            return args, kwargs

        def expand_prompt_output(_module, _args, _kwargs, output):
            if not state["pending"]:
                return output
            if not state["reduced"]:
                raise RuntimeError("Shared prefill did not reduce the prompt batch")
            state["pending"] = False
            output.past_key_values = self.engine.repeat_shared_prefill_cache(batch_size, repeats)
            output.logits = output.logits.repeat_interleave(repeats, dim=0)
            return output

        pre_handle = module.register_forward_pre_hook(reduce_prompt_batch, with_kwargs=True)
        post_handle = module.register_forward_hook(expand_prompt_output, with_kwargs=True)
        return pre_handle, post_handle

    @staticmethod
    def _pad_after_eos(output_ids, response_start, eos_token_id, pad_token_id, mask_padding=True):
        """Retain the first response EOS and pad every subsequent position."""
        response_ids = output_ids[:, response_start:]
        response_attn = (response_ids != pad_token_id) if mask_padding else torch.ones_like(response_ids,
                                                                                            dtype=torch.bool)

        if eos_token_id is None or response_ids.shape[1] == 0:
            return output_ids, response_attn.long()

        eos_ids = torch.as_tensor(eos_token_id, device=response_ids.device, dtype=response_ids.dtype).flatten()
        is_eos = (response_ids.unsqueeze(-1) == eos_ids).any(dim=-1)
        has_eos = is_eos.any(dim=-1)
        first_eos_idx = is_eos.long().argmax(dim=-1)
        positions = torch.arange(response_ids.shape[1], device=response_ids.device).unsqueeze(0)
        after_first_eos = has_eos.unsqueeze(1) & (positions > first_eos_idx.unsqueeze(1))
        first_eos = has_eos.unsqueeze(1) & (positions == first_eos_idx.unsqueeze(1))

        output_ids = output_ids.clone()
        output_ids[:, response_start:].masked_fill_(after_first_eos, pad_token_id)
        # EOS is a valid generated token even when pad_token_id == eos_token_id.
        response_attn = (response_attn | first_eos) & ~after_first_eos
        return output_ids, response_attn.long()

    # ------------------------------------------------------------------
    # Graph capture decode loop (greedy only)
    # ------------------------------------------------------------------

    @staticmethod
    def _token_selector(sampling):
        """Return a function that picks the next tokens ``[B, 1]`` from last-position logits ``[B, V]``.

        The eager paths call it after each forward; the graph path captures it
        inside the graph, so one replay picks the token along with the forward.
        Sampling applies Hugging Face's temperature, top-k and top-p warpers in
        the order ``generate()`` applies them, so every path draws from the same
        distribution as ``generate()``.
        """
        if sampling.temperature <= 0.0:
            return lambda logits: logits.argmax(dim=-1, keepdim=True)

        from transformers.generation.logits_process import (TemperatureLogitsWarper, TopKLogitsWarper,
                                                            TopPLogitsWarper)

        warpers = []
        if sampling.temperature != 1.0:
            warpers.append(TemperatureLogitsWarper(sampling.temperature))
        if sampling.top_k > 0:
            warpers.append(TopKLogitsWarper(top_k=sampling.top_k))
        if sampling.top_p < 1.0:
            warpers.append(TopPLogitsWarper(top_p=sampling.top_p))

        def sample(logits):
            # generate() also warps and samples in float32.
            scores = logits.float()
            for warper in warpers:
                # The warpers read only the scores, not the generated ids.
                scores = warper(None, scores)
            return torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1)

        return sample

    @staticmethod
    def _hf_sampling_kwargs(sampling):
        """Hugging Face ``generate()`` arguments for ``sampling``; ``temperature <= 0`` is greedy."""
        if sampling.temperature <= 0.0:
            return {"do_sample": False, "temperature": 1.0, "top_p": 1.0}
        return {
            "do_sample": True,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": max(sampling.top_k, 0),
        }

    def _generate_graph(self, prompt_ids, prompt_attn, max_new_tokens, pad_token_id, module, device, sampling):
        """Decode with DeepSpeedStaticCache + graph capture, greedy or sampled per ``sampling``.

        One replay runs a whole decode step: the forward, the choice of the next
        token, and the update of the position, attention mask and output buffer.
        """
        from transformers import StaticCache
        from deepspeed.utils.static_cache import DSStaticGDNSlot

        if getattr(module.config, "_attn_implementation", None) == "flash_attention_2":
            raise ValueError("graph capture does not support flash_attention_2")

        batch_size = prompt_ids.shape[0]
        prompt_len = prompt_ids.shape[1]
        max_len = prompt_len + max_new_tokens
        eos_token_ids = self._eos_token_ids()
        eos_ids = torch.tensor(eos_token_ids, dtype=torch.long, device=device) if eos_token_ids else None
        model_dtype = next(module.parameters()).dtype
        select_next_tokens = self._token_selector(sampling)
        repetition_penalty = self._repetition_penalty(module)

        # Hybrid models take a per-type mask dict (GDN must see None; a 2D
        # mask corrupts its conv-state init); standard models take a tensor.
        is_hybrid = "linear_attention" in (getattr(getattr(module.config, "text_config", module.config), "layer_types",
                                                   None) or [])
        # The b=1 step kernel picks the greedy token without a repetition penalty;
        # every other decode setup picks it with PyTorch ops inside the graph.
        use_step_kernel = batch_size == 1 and sampling.temperature <= 0.0 and repetition_penalty == 1.0
        state = self._get_static_graph_state(module, batch_size, max_len, device, model_dtype, is_hybrid,
                                             use_step_kernel, sampling, repetition_penalty, eos_ids)
        use_step_kernel = self._normalize_use_step_kernel(use_step_kernel, state.cache)

        def run_prefill(cache):
            prefill_mask = {"full_attention": None, "linear_attention": None} if is_hybrid else prompt_attn
            return module(
                prompt_ids,
                attention_mask=prefill_mask,
                past_key_values=cache,
                use_cache=True,
                # explicit position tensors: HF derives them from the cache
                # otherwise, which D2H-syncs and aborts stream capture on some
                # model/cache combinations (reproduced with LLaMA + StaticCache)
                cache_position=torch.arange(prompt_len, device=device),
                **self._last_logits_kwargs(module),
            )

        # --- Prefill with a static cache (correct attention semantics) ---
        prefill_cache = state.prefill_cache
        if prefill_cache is None:
            prefill_cache = self._create_prefill_cache(StaticCache, module.config, batch_size, max_len, device,
                                                       model_dtype)
        prefill_out = run_prefill(prefill_cache)
        post_prefill_signature = self._static_graph_signature(module,
                                                              batch_size,
                                                              max_len,
                                                              device,
                                                              model_dtype,
                                                              use_step_kernel,
                                                              sampling,
                                                              repetition_penalty,
                                                              eos_ids,
                                                              cache=state.cache)
        if self._group_needs_capture(state.signature != post_prefill_signature, module):
            # Drop every reference to the stale state, including the prefill
            # output and cache, before _get_static_graph_state allocates the
            # replacement; otherwise both caches and graph pools stay resident.
            self._static_graph_state = None
            prefill_out = None
            prefill_cache = None
            state = None
            state = self._get_static_graph_state(module, batch_size, max_len, device, model_dtype, is_hybrid,
                                                 use_step_kernel, sampling, repetition_penalty, eos_ids)
            prefill_cache = state.prefill_cache
            if prefill_cache is None:
                prefill_cache = self._create_prefill_cache(StaticCache, module.config, batch_size, max_len, device,
                                                           model_dtype)
            prefill_out = run_prefill(prefill_cache)
        prefill_logits = self._apply_repetition_penalty(prefill_out.logits[:, -1, :], prompt_ids, repetition_penalty,
                                                        prompt_attn)
        next_token = select_next_tokens(prefill_logits)
        if max_new_tokens == 1:
            return torch.cat([prompt_ids, next_token], dim=1)

        # --- Copy prefill KV into the decode cache ---
        # Linear-attention (GDN) slots are bound to the retained prefill cache's
        # HF slot objects, whose state management is already cudagraph-safe by
        # construction, so the prefill above already wrote their state.
        ds_cache = state.cache
        for layer_idx in range(self._cache_layer_count(ds_cache)):
            ds_layer = ds_cache.layers[layer_idx]
            if isinstance(ds_layer, DSStaticGDNSlot):
                continue
            hf_keys, hf_values = self._cache_layer_tensors(prefill_cache, layer_idx)
            if not ds_layer.is_initialized:
                # Size each layer from the model's local (e.g. AutoTP-sharded) KV tensors.
                ds_layer.lazy_initialization(hf_keys, hf_values)
            ds_layer.keys[:, :, :prompt_len, :].copy_(hf_keys[:, :, :prompt_len, :])
            ds_layer.values[:, :, :prompt_len, :].copy_(hf_values[:, :, :prompt_len, :])

        # Prompt tokens the repetition penalty counts, as _apply_repetition_penalty does.
        penalized_prompt = prompt_attn.bool() if self._repetition_penalty_ignores_padding() else True

        def load_decode_inputs():
            state.write_position.fill_(prompt_len)
            state.static_input.copy_(next_token)
            static_attn = state.static_attention
            static_attn.zero_()
            static_attn[:, :, :, :prompt_len] = prompt_attn.unsqueeze(1).unsqueeze(1).bool()
            static_attn[:, :, :, prompt_len] = True
            token_buffer = state.token_buffer
            token_buffer.zero_()
            token_buffer[:, :prompt_len] = prompt_ids
            token_buffer[:, prompt_len] = next_token.view(-1)  # first generated token per row
            penalized = state.penalized_tokens
            penalized.zero_()
            penalized[:, :prompt_len] = penalized_prompt
            penalized[:, prompt_len] = True
            if eos_ids is None:
                state.finished.zero_()
            else:
                state.finished.copy_(torch.isin(next_token, eos_ids).reshape(batch_size))

        load_decode_inputs()
        if state.graph is None:
            decode_step = self._static_decode_step(module, state, model_dtype, device, is_hybrid, use_step_kernel,
                                                   select_next_tokens, repetition_penalty, eos_ids)
            try:
                self._capture_on_all_ranks(
                    module,
                    lambda: self._capture_static_graph(module, state, decode_step, max_len, device, model_dtype,
                                                       use_step_kernel, sampling, repetition_penalty, eos_ids))
            except Exception:
                # A rank whose own capture succeeded already holds a graph its
                # peers lack; drop the state everywhere so all ranks recapture.
                self._static_graph_state = None
                raise
            # Warmup and capture may have advanced the decode inputs.
            load_decode_inputs()

        # --- Decode loop: each replay picks the next token and advances the static state on the device ---
        generated_len = prompt_len + 1
        for step in range(max_new_tokens - 1):
            # Checking for EOS synchronizes with the device, so poll only periodically.
            if eos_ids is not None and step % self._EOS_CHECK_INTERVAL == 0 and bool(state.finished.all()):
                break
            self._prepare_decode_replay(state)
            segki_replay(state.graph, get_accelerator())
            generated_len += 1

        output_len = generated_len
        if eos_ids is not None and generated_len > prompt_len + 1 and bool(state.finished.all()):
            # Like generate(), end at the step where the last row produced EOS; the
            # periodic check may have replayed a few steps past it. The caller pads
            # each row after its own first EOS.
            response = state.token_buffer[:, prompt_len:generated_len]
            first_eos = torch.isin(response, eos_ids).int().argmax(dim=1)
            output_len = prompt_len + int(first_eos.max()) + 1
        return state.token_buffer[:, :output_len].clone()

    @staticmethod
    def _prepare_decode_replay(state):
        """Run optional cache/backend planning immediately before Graph replay."""
        if getattr(state.cache, "supports_prepare_decode_replay", False):
            prepare_replay = getattr(state.cache, "prepare_decode_replay", None)
            if prepare_replay is not None:
                prepare_replay(state)

    @staticmethod
    def _graph_repetition_penalty(logits, token_ids, penalized, repetition_penalty):
        """Penalize the tokens of ``token_ids`` marked in ``penalized``, as ``_apply_repetition_penalty`` does.

        Columns not marked map to an extra vocabulary slot that is dropped, so the
        ops keep fixed shapes and need no host synchronization.
        """
        logits = logits.float()
        vocab_size = logits.shape[-1]
        present = torch.zeros((logits.shape[0], vocab_size + 1), dtype=torch.bool, device=logits.device)
        present.scatter_(1, torch.where(penalized, token_ids, vocab_size), True)
        scores = torch.where(logits < 0, logits * repetition_penalty, logits / repetition_penalty)
        return torch.where(present[:, :vocab_size], scores, logits)

    def _get_static_graph_state(self, module, batch_size, max_len, device, model_dtype, is_hybrid, use_step_kernel,
                                sampling, repetition_penalty, eos_ids):
        """Return the fixed-batch decode state for this shape and decoding setup, reset for a new prompt.

        A new state, allocated when the signature changes, has no graph yet: the
        caller prefills, loads the prompt and then captures. A caller replacing a
        state it still holds must drop its own references to it (and to anything
        holding its cache) first, or the old cache and graph pool are not freed.
        """
        from transformers import StaticCache
        from deepspeed.utils.static_cache import DeepSpeedStaticCache, DSStaticGDNSlot

        state = self._static_graph_state
        state_cache = state.cache if state is not None else None
        use_step_kernel = self._normalize_use_step_kernel(use_step_kernel, state_cache)
        signature = self._static_graph_signature(module,
                                                 batch_size,
                                                 max_len,
                                                 device,
                                                 model_dtype,
                                                 use_step_kernel,
                                                 sampling,
                                                 repetition_penalty,
                                                 eos_ids,
                                                 cache=state_cache)
        stale = state is None or state.signature != signature or not segki_graph_valid(state.graph)
        if self._group_needs_capture(stale, module, device, check_refresh=True):
            # Free the stale cache and graph pool before allocating replacements.
            self._static_graph_state = None
            state = None
            # The KV layers are sized from the prefill's local KV tensors on first use.
            cache = DeepSpeedStaticCache(module.config, max_cache_len=max_len)
            prefill_cache = None
            if is_hybrid:
                prefill_cache = self._create_static_cache(StaticCache, module.config, batch_size, max_len, device,
                                                          model_dtype)
                for layer_idx, ds_layer in enumerate(cache.layers):
                    if isinstance(ds_layer, DSStaticGDNSlot):
                        ds_layer.bind(prefill_cache.layers[layer_idx])
            # per-row positions: the batched step and decode-attention kernels
            # advance one entry per sequence (a shared scalar would race)
            write_pos = torch.zeros(batch_size, dtype=torch.long, device=device)
            cache.set_write_position(write_pos)
            use_step_kernel = self._normalize_use_step_kernel(use_step_kernel, cache)
            signature = self._static_graph_signature(module,
                                                     batch_size,
                                                     max_len,
                                                     device,
                                                     model_dtype,
                                                     use_step_kernel,
                                                     sampling,
                                                     repetition_penalty,
                                                     eos_ids,
                                                     cache=cache)
            state = _StaticGraphState(
                signature,
                cache,
                prefill_cache,
                write_pos,
                static_input=torch.zeros(batch_size, 1, dtype=torch.long, device=device),
                # Full-width causal mask for the full-attention layers; each step
                # reveals the position of its output token in place (graph-replay safe).
                static_attention=torch.zeros(batch_size, 1, 1, max_len, dtype=torch.bool, device=device),
                # Prompt and generated tokens; each step writes its output token one position ahead.
                token_buffer=torch.zeros(batch_size, max_len, dtype=torch.long, device=device),
                penalized_tokens=torch.zeros(batch_size, max_len, dtype=torch.bool, device=device),
                finished=torch.zeros(batch_size, dtype=torch.bool, device=device),
                eos_ids=eos_ids,
            )
            self._static_graph_state = state

        # Resetting the GDN slots also resets the prefill cache they are bound to.
        state.cache.reset()
        if state.prefill_cache is not None:
            state.prefill_cache.reset()
        return state

    @staticmethod
    def _normalize_use_step_kernel(use_step_kernel, cache):
        """Apply cache capability constraints once for the full static decode path."""
        if cache is None:
            return use_step_kernel
        return use_step_kernel and getattr(cache, "supports_fused_decode_step", True)

    def _static_graph_signature(self,
                                module,
                                batch_size,
                                max_len,
                                device,
                                model_dtype,
                                use_step_kernel,
                                sampling,
                                repetition_penalty,
                                eos_ids,
                                cache=None):
        # Token selection is captured with the forward, so the decoding settings are part of the graph.
        use_step_kernel = self._normalize_use_step_kernel(use_step_kernel, cache)
        decode_signature = (use_step_kernel, sampling.temperature, sampling.top_k, sampling.top_p, repetition_penalty,
                            None if eos_ids is None else tuple(eos_ids.tolist()))
        cache_signature = cache.graph_signature_extra() if cache is not None else ()
        return self._graph_signature(module, batch_size, max_len, device, model_dtype,
                                     extra=cache_signature) + (decode_signature, )

    def _static_decode_step(self, module, state, model_dtype, device, is_hybrid, use_step_kernel, select_next_tokens,
                            repetition_penalty, eos_ids):
        """Return the decode step that ``_capture_static_graph`` captures for ``state``."""
        batch_size = state.static_input.shape[0]
        ds_cache = state.cache
        write_pos = state.write_position
        static_token = state.static_input
        static_attn = state.static_attention
        token_buffer = state.token_buffer
        penalized = state.penalized_tokens
        # Persistent decode position tensors as VIEWS of write_pos: the
        # captured forwards read this memory, and the step advances write_pos
        # itself — so replays see the new position with no host-side updates.
        static_cache_pos = write_pos[:1]
        static_pos_ids = write_pos.unsqueeze(1)
        # Eager attention adds the mask to the scores, so it needs an additive
        # mask. It is built inside the graph from the boolean one.
        additive_mask = getattr(module.config, "_attn_implementation", None) == "eager"

        use_step_kernel = self._normalize_use_step_kernel(use_step_kernel, ds_cache)
        step_op = None
        if use_step_kernel:
            try:
                from deepspeed.ops.module_inject import get_fused_glu_op
                candidate = get_fused_glu_op()
                if hasattr(candidate, "decode_step_graph"):
                    step_op = candidate
            except Exception:
                step_op = None

        def decode_step():
            if getattr(ds_cache, "supports_graph_metadata_hook", False):
                update_graph_metadata = getattr(ds_cache, "update_graph_metadata", None)
                if update_graph_metadata is not None:
                    update_graph_metadata(write_pos)

            causal_mask = static_attn
            if additive_mask:
                causal_mask = torch.zeros(static_attn.shape, dtype=model_dtype,
                                          device=device).masked_fill_(~static_attn,
                                                                      torch.finfo(model_dtype).min)
            # Decode-step mask argument: the per-type dict for hybrid models,
            # the plain 4-D tensor for standard full-attention ones.
            decode_mask = {"full_attention": causal_mask, "linear_attention": None} if is_hybrid else causal_mask
            logits = module(
                static_token,
                attention_mask=decode_mask,
                past_key_values=ds_cache,
                use_cache=True,
                cache_position=static_cache_pos,
                position_ids=static_pos_ids,
            ).logits[:, -1, :]
            # The fused kernel takes only CUDA bf16 logits; other dtypes keep the PyTorch step.
            if (step_op is not None and logits.dtype is torch.bfloat16 and get_accelerator().on_accelerator(logits)):
                # argmax -> next input token -> advance write_pos -> reveal mask -> output buffer
                step_op.decode_step_graph(logits.contiguous(), static_token.view(batch_size, 1), write_pos,
                                          static_attn, token_buffer)
                next_token = static_token
            else:
                if repetition_penalty != 1.0:
                    logits = self._graph_repetition_penalty(logits, token_buffer, penalized, repetition_penalty)
                next_token = select_next_tokens(logits)
                static_token.copy_(next_token)
                write_pos.add_(1)
                # The output token is the next step's input, at the advanced position.
                next_pos = write_pos.unsqueeze(1)
                token_buffer.scatter_(1, next_pos, next_token)
                penalized.scatter_(1, next_pos, True)
                static_attn.view(batch_size, -1).scatter_(1, next_pos, True)
            if state.eos_ids is not None:
                state.finished.logical_or_(torch.isin(next_token, state.eos_ids).reshape(batch_size))

        return decode_step

    def _capture_static_graph(self, module, state, decode_step, max_len, device, model_dtype, use_step_kernel,
                              sampling, repetition_penalty, eos_ids):
        """Capture ``decode_step`` for ``state`` from its loaded prompt."""
        batch_size = state.static_input.shape[0]
        ds_cache = state.cache
        write_pos = state.write_position

        # Replace SDPA in the full-attention layers with the custom
        # decode_attn kernel for the b=1 decode steps (prefill and any
        # non-graph path keep the original forward). Must happen before the
        # warmup forwards so the captured graph records the kernel.
        module._ki_fused_norm_patched = 0
        if self.use_segki:
            # Installing replaces model-owned tensors (RoPE tables, norm scales) that
            # another rollout's graph over this model may read, so advance the model's
            # generation and keep this state's signature current, even after a partial install.
            module._ki_refresh_generation = getattr(module, "_ki_refresh_generation", 0) + 1
            try:
                from deepspeed.module_inject.segment_ki import install_decode_attention, install_fused_norm, install_lm_head
                from deepspeed.ops.module_inject import get_fused_glu_op
                attn_op = get_fused_glu_op()
                # Full-length RoPE tables for the fused q-side path; positions
                # are indexed on-device at replay time, so the addresses stay
                # fixed for the captured graph.
                cos_t = sin_t = None
                rotary = getattr(getattr(module, "model", module), "rotary_emb", None)
                if rotary is not None:
                    with torch.no_grad():
                        positions = torch.arange(max_len, device=device)[None, :]
                        if hasattr(rotary, "mrope_section"):
                            # MRoPE rotary expects [3, batch, seq] positions; text-only
                            # rows use the same positions for all three sections
                            positions = positions[None].expand(3, 1, -1)
                        cos_t, sin_t = rotary(torch.zeros(1, max_len, dtype=model_dtype, device=device), positions)
                        cos_t = cos_t[0].float().contiguous()
                        sin_t = sin_t[0].float().contiguous()
                if hasattr(attn_op, "decode_attn"):
                    install_decode_attention(module, write_pos, attn_op, cos_table=cos_t, sin_table=sin_t)
                module._ki_fused_norm_patched = install_fused_norm(module, attn_op)
                install_lm_head(module, attn_op)
            except Exception as e:
                # The install chain shares one try: a failure in any part (rope
                # tables, decode attention, fused norm, lm head) skips the
                # installs after it, while those before it stay active. Both
                # forwards are numerically correct, but the skipped kernel gains
                # are lost; make that visible instead of looking like slow decoding.
                logger.warning_once(f"segKI decode install failed ({type(e).__name__}: {e}); kernels installed "
                                    f"before the failure stay active, the rest of decode runs the HF forward.")
                module._ki_fused_norm_patched = 0
            state.signature = self._static_graph_signature(module,
                                                           batch_size,
                                                           max_len,
                                                           device,
                                                           model_dtype,
                                                           use_step_kernel,
                                                           sampling,
                                                           repetition_penalty,
                                                           eos_ids,
                                                           cache=ds_cache)

        # Snapshot the GDN states right after prefill: the warmup forwards
        # advance conv/recurrent states by extra steps, so they must be
        # restored before capture or every replay starts from corrupted state.
        gdn_snapshot = []
        for ds_layer in ds_cache.layers:
            if type(ds_layer).__name__ == "DSStaticGDNSlot":
                cs, rs = ds_layer.conv_states[0], ds_layer.recurrent_states[0]
                gdn_snapshot.append((cs, rs, cs.clone(), rs.clone()))

        def restore_gdn_states():
            for cs, rs, cs0, rs0 in gdn_snapshot:
                cs.copy_(cs0)
                rs.copy_(rs0)

        # Remove forward hooks (they synchronize — illegal during graph capture)
        saved_pre = dict(module._forward_pre_hooks)
        saved_post = dict(module._forward_hooks)
        module._forward_pre_hooks.clear()
        module._forward_hooks.clear()
        # Warmup draws random numbers when sampling; restore the generator so the
        # rollout draws the same ones as without capture.
        rng_state = get_accelerator().get_rng_state()
        start_pos = write_pos.clone()

        try:
            with _disable_autocast_weight_cache():
                # Warmup on side stream. Each step advances the position, so every
                # warmup starts from the prompt to stay inside the cache.
                s = get_accelerator().Stream()
                s.wait_stream(get_accelerator().current_stream())
                with get_accelerator().stream(s):
                    for _ in range(3):
                        write_pos.copy_(start_pos)
                        decode_step()
                get_accelerator().current_stream().wait_stream(s)
                write_pos.copy_(start_pos)
                restore_gdn_states()

                try:
                    with segki_capture(module, get_accelerator()) as graph:
                        decode_step()
                except Exception as e:
                    raise _GraphCaptureFailed() from e

                # Restore the GDN states, so the first replay does not start from a
                # state that already consumed the first decode token.
                restore_gdn_states()
        finally:
            module._forward_pre_hooks.update(saved_pre)
            module._forward_hooks.update(saved_post)
            get_accelerator().set_rng_state(rng_state)

        state.graph = graph

    def sync_weights(self, step: int) -> None:  # noqa: ARG002
        """Invalidate derived-weight caches after in-place weight updates.

        The colocated hybrid engine reads weights live, so there is
        nothing to push -- but the injected forwards cache tensors
        derived from the weights, and an in-place write (arena or reshard
        sync) leaves those stale. Every training-step entry goes through
        here, so each sync source invalidates uniformly instead of
        relying on callers to remember refresh_weights(). If another rollout
        holds an incompatible cache, generate() raises RolloutInvalidatedError
        until the deferred refresh succeeds. A partial refill also blocks
        other modules using that cache. A deferred failure is logged.
        Correct the failure and repeat sync_weights() before retrying.
        """
        self.refresh_weights()

    def shutdown(self) -> None:
        """Release the captured decode graphs and their static caches.

        The rollout stays usable and captures again on the next graph rollout.
        Under tensor parallelism the graphs hold captured collectives, so release
        them before destroying the process group.
        """
        if self._continuous_graph_state is None and self._static_graph_state is None:
            return
        get_accelerator().synchronize()
        self._release_graphs()
