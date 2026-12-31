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

import hashlib
import itertools
import math
import time
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from inspect import signature
from typing import ClassVar, Dict, Optional, Set, Tuple

import torch
from torch.multiprocessing.reductions import StorageWeakRef

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.module_inject.segment_ki import RolloutInvalidatedError, segki_capture, segki_graph_valid, segki_replay
from deepspeed.runtime.rollout.base import (FinishState, RolloutBatch, RolloutConfig, RolloutEngine, RolloutRequest,
                                            SamplingConfig)
from deepspeed.runtime.rollout.continuous_batching import (ContinuousBatchRequest, ContinuousBatchScheduler,
                                                           plan_prefill_buckets)
from deepspeed.runtime.zero.linear import _get_autocast_dtype, _is_autocast_enabled
from deepspeed.utils import logger


@contextmanager
def _full_vocabulary_logits(module):
    """Have AutoTP's vocabulary-parallel output heads gather their logits while the rollout decodes."""
    modules = getattr(module, "modules", None)
    heads = [m for m in modules() if getattr(m, "is_vocab_parallel_lm_head", False)] if callable(modules) else []
    previous = [getattr(head, "gather_output", False) for head in heads]
    for head in heads:
        head.gather_output = True
    try:
        yield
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


class _SampledLogProbRecorder:
    """A logits processor that records the log-prob of each token ``generate()`` samples.

    ``generate()`` runs custom processors after its repetition penalty and before its temperature, top-k and top-p
    warpers. Each call keeps the log-softmax of the scores after ``temperature`` and, on the next call, reads it at
    the token sampled from them; ``finish`` reads the final step at the tokens it produced.
    """

    def __init__(self, temperature=1.0):
        self.temperature = temperature
        self.steps = []
        self.previous = None

    def __call__(self, input_ids, scores):
        if self.previous is not None:
            self.steps.append(self.previous.gather(1, input_ids[:, -1:]))
        self.previous = torch.log_softmax(scores.float() / self.temperature, dim=-1)
        return scores

    def finish(self, last_tokens):
        """Return the log-probs ``[batch, steps]``, given the tokens ``[batch, 1]`` of the final step."""
        self.steps.append(self.previous.gather(1, last_tokens))
        self.previous = None
        return torch.cat(self.steps, dim=1)


class _TokenSelector:
    """Picks next tokens from last-position logits the way ``generate()`` does.

    It applies the repetition penalty, then temperature and top-k or top-p, and returns each token with its log-prob
    after temperature, or ``None`` when log-probs are not wanted. Greedy decoding reads the log-probs at temperature 1.

    With a repetition penalty it keeps a mask of the tokens each row has seen: a caller starts a row's history from
    its prompt, and the selector adds every token it picks. Rows are cache rows; ``rows=None`` means the leading
    ``logits.shape[0]`` rows.
    """

    def __init__(self, sampling, repetition_penalty=1.0, num_rows=None, return_log_probs=False):
        self.temperature = sampling.temperature
        self.repetition_penalty = repetition_penalty
        self.num_rows = num_rows
        self.return_log_probs = return_log_probs
        self.seen = None
        self.warpers = []
        if self.temperature > 0.0 and (sampling.top_k > 0 or sampling.top_p < 1.0):
            from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper
            if sampling.top_k > 0:
                self.warpers.append(TopKLogitsWarper(top_k=sampling.top_k))
            if sampling.top_p < 1.0:
                self.warpers.append(TopPLogitsWarper(top_p=sampling.top_p))

    def start(self, prompt_ids, prompt_mask=None, rows=None, vocab_size=None):
        """Reset the history of ``rows`` to ``prompt_ids``.

        Positions where ``prompt_mask`` is 0 are left out when the installed Transformers' ``generate()`` leaves
        padding out of the penalty too.
        """
        if self.repetition_penalty == 1.0:
            return
        if prompt_mask is not None and not HybridEngineRollout._repetition_penalty_ignores_padding():
            prompt_mask = None
        if self.seen is None:
            self.seen = torch.zeros(self.num_rows or prompt_ids.shape[0],
                                    vocab_size,
                                    dtype=torch.bool,
                                    device=prompt_ids.device)
        vocab_size = self.seen.shape[1]
        # Masked positions write to a spare column that is then dropped.
        if prompt_mask is not None:
            prompt_ids = prompt_ids.masked_fill(prompt_mask == 0, vocab_size)
        seen = torch.zeros(prompt_ids.shape[0], vocab_size + 1, dtype=torch.bool, device=prompt_ids.device)
        seen = seen.scatter_(1, prompt_ids, True)[:, :vocab_size]
        if rows is None:
            self.seen[:prompt_ids.shape[0]] = seen
        else:
            self.seen[rows] = seen

    def first(self, logits, prompt_ids, prompt_mask=None, rows=None, tokens=None):
        """Start the history of ``rows`` from their prompts, then pick their first tokens, or take ``tokens``."""
        self.start(prompt_ids, prompt_mask, rows, vocab_size=logits.shape[-1])
        return self(logits, rows, tokens)

    def record(self, tokens, rows=None):
        """Add tokens picked elsewhere to the history of ``rows``."""
        if self.seen is None:
            return
        if rows is None:
            self.seen[:tokens.shape[0]].scatter_(1, tokens, True)
        else:
            self.seen[rows] = self.seen[rows].scatter(1, tokens, True)

    def keep(self, keep_rows):
        """Move the histories of ``keep_rows`` to the leading rows, as a batch compaction does."""
        if self.seen is not None and keep_rows.numel():
            self.seen[:keep_rows.numel()] = self.seen[keep_rows]

    def __call__(self, logits, rows=None, tokens=None):
        """Pick the next tokens of ``rows`` from ``logits``, or take ``tokens`` already picked from them."""
        if self.seen is not None:
            seen = self.seen[:logits.shape[0]] if rows is None else self.seen[rows]
            # generate() penalizes in float32, before any warper.
            logits = logits.float()
            penalty = self.repetition_penalty
            logits = torch.where(seen, torch.where(logits < 0, logits * penalty, logits / penalty), logits)
        if self.temperature <= 0.0:
            scores = logits
            if tokens is None:
                tokens = scores.argmax(dim=-1, keepdim=True)
        else:
            # generate() also warps and samples in float32.
            scores = logits.float() / self.temperature
            for warper in self.warpers:
                # The warpers read only the scores, not the generated ids.
                scores = warper(None, scores)
            if tokens is None:
                tokens = torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1)
        log_probs = torch.log_softmax(scores.float(), dim=-1).gather(1, tokens) if self.return_log_probs else None
        self.record(tokens, rows)
        return tokens, log_probs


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


class _RowBudgetStoppingCriteria:
    """Finish each row of ``generate()`` once it has generated its own budget of tokens."""

    def __init__(self, response_start, row_budgets):
        self.response_start = response_start
        self.row_budgets = row_budgets

    def __call__(self, input_ids, scores, **kwargs):  # noqa: ARG002
        return self.row_budgets.to(input_ids.device) <= input_ids.shape[1] - self.response_start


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
    """Stop all local sequences only after every rank has finished each of its rows.

    A row finishes on an EOS id or, with ``row_budgets``, once it has generated its own budget.
    """

    def __init__(self, response_start, eos_token_id, work_remaining, row_budgets=None):
        self.response_start = response_start
        self.eos_token_ids = torch.as_tensor(eos_token_id if eos_token_id is not None else [],
                                             dtype=torch.long).flatten()
        self.work_remaining = work_remaining
        self.row_budgets = row_budgets

    def __call__(self, input_ids, scores, **kwargs):  # noqa: ARG002
        response_ids = input_ids[:, self.response_start:]
        eos_token_ids = self.eos_token_ids.to(device=input_ids.device, dtype=input_ids.dtype)
        row_finished = (response_ids.unsqueeze(-1) == eos_token_ids).any(dim=-1).any(dim=-1)
        if self.row_budgets is not None:
            row_finished |= self.row_budgets.to(input_ids.device) <= response_ids.shape[1]
        local_work_remaining = (~row_finished).any().to(dtype=torch.int32)
        global_work_remaining = self.work_remaining(local_work_remaining)
        # This is a rank-global decision, so a scalar preserves the same
        # behavior for every local sequence and remains compatible with older
        # Transformers releases that apply Python ``any`` to criterion results.
        return not global_work_remaining


@dataclass
class HybridEngineRolloutConfig(RolloutConfig):
    """Configuration for HybridEngineRollout.

    ``return_log_probs`` records the log-probability of every generated token,
    after temperature, in ``RolloutBatch.rollout_log_probs``. It selects the
    decode graph (the batch-of-one step kernel picks tokens inside the graph and
    returns no logits), so it is set per rollout, not per call. Sampling with it requires
    ``top_p=1`` and ``top_k<=0``, since a training forward cannot reproduce the
    truncated distribution.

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
    engine: ClassVar[str] = "hybrid_engine"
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
    return_log_probs: bool = False
    # Paged KV cache: block-table attention over a shared block pool instead of
    # one dense row per sequence. ``enable_paged_prefill`` writes prompts straight
    # into pages, and ``enable_prefix_reuse`` claims complete prompt-prefix blocks
    # instead of recomputing them. The FlashInfer switches swap the attention kernels.
    use_paged_cache: bool = False
    paged_block_size: Optional[int] = None
    enable_paged_prefill: bool = False
    enable_prefix_reuse: bool = False
    use_flashinfer_prefill: bool = False
    use_flashinfer_decode: bool = False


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
    # Padded output position for the token buffer. Paged rows write KV at a
    # compact front, which can differ from the padded prompt width; the token
    # buffer and its mask stay in padded response coordinates.
    output_position: torch.Tensor
    static_input: torch.Tensor
    static_attention: torch.Tensor
    token_buffer: torch.Tensor
    # Token positions the repetition penalty counts.
    penalized_tokens: torch.Tensor
    # Rows that have produced EOS.
    finished: torch.Tensor
    # The EOS ids the captured step reads; the state keeps them alive for the graph.
    eos_ids: torch.Tensor = None
    # With return_log_probs, each generated token's log-prob, at the token's position in token_buffer.
    log_probs: torch.Tensor = None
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
        self.return_log_probs = bool(getattr(cfg, 'return_log_probs', False)) if cfg else False
        self._last_profile = None
        self._continuous_graph_state = None
        self._static_graph_state = None
        self._last_continuous_stats = None
        self._generation_defaults = None

        self.graph_capture_batch_sizes = getattr(cfg, 'graph_capture_batch_sizes', None) if cfg else None
        self.use_paged_cache = getattr(cfg, 'use_paged_cache', False) if cfg else False
        self.paged_block_size = getattr(cfg, 'paged_block_size', None) if cfg else None
        self.enable_paged_prefill = getattr(cfg, 'enable_paged_prefill', False) if cfg else False
        self.enable_prefix_reuse = getattr(cfg, 'enable_prefix_reuse', False) if cfg else False
        self.use_flashinfer_prefill = getattr(cfg, 'use_flashinfer_prefill', False) if cfg else False
        self.use_flashinfer_decode = getattr(cfg, 'use_flashinfer_decode', False) if cfg else False
        if self.use_paged_cache:
            autotp_size = self._configured_autotp_size()
            if autotp_size is not None and autotp_size > 1:
                raise ValueError("paged cache does not support tensor-parallel shards yet; "
                                 "run the rollout without AutoTP or use the dense cache")
            from deepspeed.runtime.rollout.paged_cache import install_paged_attention
            install_paged_attention(self.engine.module)
        self.use_segki = cfg is not None and getattr(cfg, 'use_segki', False)
        if self.use_segki:
            self._segki_report = self._apply_segki()
        else:
            self._segki_report = None

    def refresh_weights(self) -> None:
        """Handshake for in-place weight updates (arena / reshard syncs).

        Call between batches, after the weight writes are visible. Registered
        caches can be rebuilt in place or replaced. Affected graphs must stop
        reading before either change and are recaptured on the next rollout.
        Stateless kernels and composite fallbacks keep their graphs if no
        installer on the model holds derived weights.

        Installed modules refresh their registered weight caches, and each
        shared backend with derived state is refreshed once.
        """
        from deepspeed.module_inject.segment_ki import segki_injected, segki_refresh
        # Resolve through the engine like every other module access; unit
        # tests hand us SimpleNamespace(module=...) engines.
        module = getattr(self.engine, "module", None)
        if module is None:
            module = getattr(self, "module", None)
        # Another rollout over the same model may have installed the kernels.
        if module is None or not segki_injected(module):
            return

        # The shared refresh drains outstanding reads before releasing any tensors.
        try:
            segki_refresh(module)
        finally:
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
        """Generate a response for every prompt row, with stable weights.

        ``sampling.max_new_tokens`` may give each prompt row its own limit. Continuous batching retires each row at
        its limit. The static batch decodes up to the largest limit, as ``generate()`` does, and each row stops at its
        own.

        Raises:
            RolloutInvalidatedError: A decode graph was invalidated mid-batch.
                Once the update succeeds, retry the full request with fresh KV state.
        """
        self._check_log_prob_sampling(sampling)
        if self.use_paged_cache and self.return_log_probs:
            raise ValueError("paged cache does not support return_log_probs yet")
        sampling, row_budgets = self._get_row_budgets(request, sampling)
        # Once per call is enough: the ranks then run the same forwards and draw the same samples.
        self._sync_rng_across_tp()
        with _full_vocabulary_logits(self.engine.module):
            if sampling.continuous_batch_size is not None:
                return self._generate_continuous(request, sampling, sampling.continuous_batch_size, row_budgets)
            if self.use_paged_cache and not self.use_graph_capture:
                # The paged cache is driven by an engine-owned decode loop: continuous
                # batching, or the captured graph path. HuggingFace generate() owns its
                # loop and never advances the paged write positions.
                raise ValueError(
                    "paged cache requires continuous batching or graph capture (set "
                    "SamplingConfig.continuous_batch_size or HybridEngineRolloutConfig(use_graph_capture=True))")
            return self._generate_batched(request, sampling, row_budgets=row_budgets)

    def _get_row_budgets(self, request, sampling):
        """``sampling`` with ``max_new_tokens`` as the call's largest limit, and each prompt row's limit as a CPU
        tensor, or ``None`` when every row has the call's limit."""
        batch_size = request.prompt_ids.shape[0]
        row_budgets = None
        max_new_tokens = sampling.max_new_tokens
        if isinstance(max_new_tokens, list):
            if len(max_new_tokens) != batch_size:
                raise ValueError(f"max_new_tokens has {len(max_new_tokens)} entries for {batch_size} prompt rows")
            row_budgets = torch.tensor(max_new_tokens, dtype=torch.long)
            max_new_tokens = int(row_budgets.max().item())
        zero3_sync = self._zero3_work_remaining() if sampling.continuous_batch_size is None else None
        if (zero3_sync is not None and dist.is_initialized()
                and dist.get_world_size(group=zero3_sync.process_group) > 1):
            # ZeRO-3 ranks run the same forwards, so they decode up to the same length, whether a rank passed one
            # limit or one per row; a rank whose limit is raised still stops each row at its own.
            largest = torch.tensor(max_new_tokens, device=get_accelerator().current_device_name())
            dist.all_reduce(largest, op=dist.ReduceOp.MAX, group=zero3_sync.process_group)
            if row_budgets is None and int(largest.item()) > max_new_tokens:
                row_budgets = torch.full((batch_size, ), max_new_tokens, dtype=torch.long)
            max_new_tokens = int(largest.item())
        if max_new_tokens == sampling.max_new_tokens:
            return sampling, row_budgets
        return replace(sampling, max_new_tokens=max_new_tokens), row_budgets

    def _check_log_prob_sampling(self, sampling):
        """Reject sampling settings whose log-probs a training forward cannot reproduce."""
        if not self.return_log_probs:
            return
        if sampling.temperature > 0.0 and (sampling.top_p < 1.0 or sampling.top_k > 0):
            raise ValueError("return_log_probs requires top_p=1 and top_k<=0 when sampling")
        repetition_penalty = self._repetition_penalty(self.engine.module)
        if repetition_penalty != 1.0:
            logger.warning_once(f"HybridEngineRollout: return_log_probs with repetition_penalty={repetition_penalty}: "
                                "a training forward cannot reproduce the recorded log-probs")

    def _parallel_layout_candidates(self):
        yield self.engine
        model = getattr(self.engine, "module", None)
        if isinstance(model, torch.nn.Module):
            # modules() visits the root first. Only descend when a wrapper hides the engine's layout.
            yield from model.modules()
        elif model is not None:
            yield model

    def _tensor_parallel_groups(self):
        from deepspeed.module_inject.layers import TensorParallel_Layer
        from deepspeed.utils import groups
        layer_group = None
        for candidate in self._parallel_layout_candidates():
            mpu = getattr(candidate, "mpu", None)
            if isinstance(mpu, groups.TensorParallelGroups):
                return mpu
            if isinstance(candidate, torch.nn.Module):
                tp_group = groups.get_module_handle(candidate, "_ds_autotp_group")
                if tp_group is not None:
                    dp_group = groups.get_module_handle(candidate, "_ds_autotp_dp_group")
                    return groups.TensorParallelGroups(dp_group, tp_group, process_wide=False)
                if layer_group is None and isinstance(candidate, TensorParallel_Layer):
                    layer_group = candidate.mp_group
        if layer_group is not None:
            return groups.TensorParallelGroups(None, layer_group)
        return groups

    def _configured_autotp_size(self):
        for candidate in self._parallel_layout_candidates():
            autotp_size = getattr(candidate, "autotp_size", None)
            if callable(autotp_size):
                autotp_size = autotp_size()
            if isinstance(autotp_size, int):
                return autotp_size
            if isinstance(candidate, torch.nn.Module):
                autotp_size = candidate.__dict__.get("ds_autotp_size")
                if isinstance(autotp_size, int):
                    return autotp_size
                # A plain data parallel engine's model: another engine's process-wide TP groups are not its own.
                if candidate.__dict__.get("_ds_autotp_tp_world_size") == 1:
                    return 1
        return None

    def _tensor_parallel_size(self):
        """Return the AutoTP size from the engine, or from DeepSpeed's tensor-parallel group for wrapped engines."""
        size = self._configured_autotp_size()
        if size is not None:
            return size
        if not dist.is_initialized():
            return 1
        try:
            size = self._tensor_parallel_groups().get_tensor_model_parallel_world_size()
        except AssertionError:
            return 1
        logger.warning_once("HybridEngineRollout: the engine does not report autotp_size(); using the size of "
                            f"DeepSpeed's tensor-parallel group ({size}) to share the random state.")
        return size

    def _sync_rng_across_tp(self):
        """Share the random state across each AutoTP group, so that its ranks sample the same tokens."""
        if self._tensor_parallel_size() <= 1:
            return
        tp_groups = self._tensor_parallel_groups()
        accelerator = get_accelerator()
        state = accelerator.get_rng_state().to(accelerator.current_device_name())
        dist.broadcast(state,
                       tp_groups.get_tensor_model_parallel_src_rank(),
                       group=tp_groups.get_tensor_model_parallel_group())
        accelerator.set_rng_state(state.cpu())

    def _generation_kwargs(self, sampling, attention_mask, pad_token_id, module=None, row_budgets=None):
        zero3_sync = self._zero3_work_remaining()
        eos_token_ids = self._eos_token_ids()
        # A single id stays a scalar, as generate() and generation-config preparers received it before.
        eos_token_ids = eos_token_ids[0] if len(eos_token_ids) == 1 else (eos_token_ids or None)
        stopping_criteria = None
        if zero3_sync is not None:
            # Every rank installs the criterion, since it all-reduces each step: whether a rank has EOS ids or rows
            # with smaller budgets must not decide whether it joins.
            stopping_criteria = [
                _GlobalEosStoppingCriteria(attention_mask.shape[1], eos_token_ids, zero3_sync, row_budgets)
            ]
        elif row_budgets is not None:
            stopping_criteria = [_RowBudgetStoppingCriteria(attention_mask.shape[1], row_budgets)]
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

    def _generate_batched(self, request, sampling, row_budgets=None):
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

        # Each sample of a prompt shares its row's budget.
        if row_budgets is not None:
            row_budgets = row_budgets.to(device=device).repeat_interleave(n, dim=0)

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
            log_probs = None
            if use_graph_capture and not needs_pad_fallback:
                output_ids, log_probs = self._generate_graph(prompt_ids, prompt_attn, max_new_tokens, module, device,
                                                             sampling)
            else:
                if self.use_paged_cache:
                    raise ValueError("paged cache requires the captured graph path, but this call falls back to "
                                     "module.generate() (no graph support on this accelerator, or a padded prompt "
                                     "with use_segki)")
                generate_kwargs = self._generation_kwargs(sampling,
                                                          prompt_attn,
                                                          pad_token_id,
                                                          module if self.adaptive_prefill else None,
                                                          row_budgets=row_budgets)
                recorder = None
                if self.return_log_probs:
                    # output_scores would keep a [batch, vocab] tensor per step until generate() returns; the
                    # recorder keeps only each sampled token's log-prob.
                    from transformers import LogitsProcessorList
                    recorder = _SampledLogProbRecorder(generate_kwargs["temperature"])
                    generate_kwargs["logits_processor"] = LogitsProcessorList([recorder])
                output_ids = module.generate(prompt_ids, **generate_kwargs)
                if recorder is not None:
                    log_probs = recorder.finish(output_ids[:, -1:])
        finally:
            for handle in shared_prefill_handles:
                handle.remove()
            for handle in forward_profile_handles:
                handle.remove()

        if self.enable_profiling:
            accelerator.synchronize()
            generation_end = time.perf_counter()

        # The batch decodes to its largest budget, and ZeRO-3 generation ignores EOS so every rank runs the same
        # number of parameter-gather collectives: end each row at its first EOS or its own budget.
        output_ids, response_attn, response_lengths, finish_reasons = self._finish_responses(
            output_ids,
            response_start=prompt_len,
            eos_token_id=self._eos_token_ids() or None,
            pad_token_id=pad_token_id,
            max_new_tokens=row_budgets if row_budgets is not None else max_new_tokens,
        )

        # Build attention mask: pad positions (both left padding from prompt
        # and right padding from EOS / shorter sequences) are 0.
        response_start = prompt_len
        attention_mask = (output_ids != pad_token_id).long()
        attention_mask[:, response_start:] = response_attn
        for i in range(total):
            prompt_valid = request.prompt_attention_mask[i // n if B > 1 else 0]
            attention_mask[i, :prompt_len] = prompt_valid

        rollout_log_probs = None
        if self.return_log_probs:
            # Positions after a row's first EOS hold padding, not generated tokens.
            rollout_log_probs = log_probs.float() * response_attn.to(log_probs.device)
        rollout_batch = RolloutBatch(
            input_ids=output_ids,
            attention_mask=attention_mask,
            response_start_idx=torch.full((total, ), response_start, dtype=torch.long, device=device),
            rollout_log_probs=rollout_log_probs,
            response_lengths=response_lengths,
            finish_reasons=finish_reasons,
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
            num_generated_tokens = int(response_lengths.sum().item())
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
    def _generate_continuous(self, request, sampling, max_batch_size, row_budgets=None):
        """Generate independent greedy requests in an experimental continuous batch.

        Continuous batching currently requires one prompt row per request and
        greedy decoding. Completed rows retire immediately and pending prompts
        prefill into the released rows before the next decode step. Each row
        retires at its entry of ``row_budgets`` when given.
        """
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
        budgets = (row_budgets.tolist() if row_budgets is not None else [sampling.max_new_tokens] * batch_size)
        max_positions = getattr(module.config, "max_position_embeddings", None)
        if isinstance(max_positions, int):
            # Positions come from each row's mask, so its attended prompt tokens count, not the padded width.
            if any(int(effective_lengths[index]) + budgets[index] > max_positions for index in range(batch_size)):
                raise ValueError("continuous batching request exceeds the model maximum position embeddings")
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
                                                   budgets=budgets,
                                                   prompt_lengths=prompt_lengths,
                                                   generation_config=prepared_generation_config,
                                                   profile=profile)

        # Positions come from each row's mask, so the cache is storage and may be wider than any row's context.
        if self.continuous_cache_capacity is not None:
            if self.continuous_cache_capacity < prompt_len:
                raise ValueError("continuous_cache_capacity must be at least the padded prompt length")
            max_cache_len = self.continuous_cache_capacity
        else:
            max_cache_len = (prompt_len +
                             sampling.max_new_tokens if align_decode_fronts else self._estimate_continuous_cache_len(
                                 prompt_len, [sampling.max_new_tokens] * batch_size, max_batch_size))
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
            output = self._generate_batched(request, sampling, row_budgets=row_budgets)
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
        selector = _TokenSelector(sampling, self._repetition_penalty(module, prepared_generation_config),
                                  max_batch_size, self.return_log_probs)

        scheduler_start = self._profile_start(profile)
        scheduler = ContinuousBatchScheduler(max_batch_size, sampling.max_new_tokens)
        request_by_id = {}
        responses = {}
        # With return_log_probs, the log-prob of every token in responses, as [1, 1] tensors.
        response_log_probs = {}
        request_order = (sorted(range(len(requests)), key=lambda request_id: -prompt_lengths[request_id])
                         if align_decode_fronts else range(len(requests)))
        for request_id in request_order:
            request = requests[request_id]
            scheduler.submit(ContinuousBatchRequest(request_id, max_new_tokens=budgets[request_id]))
            request_by_id[request_id] = request
            responses[request_id] = []
            response_log_probs[request_id] = []
        self._profile_end(profile, "scheduler_overhead_ms", scheduler_start)

        cache_start = self._profile_start(profile)
        if self.use_paged_cache:
            cache = self._create_paged_cache(module, max_batch_size, max_cache_len, device, model_dtype)
        else:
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
        next_log_probs = {}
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
                    selector.keep(keep_slots)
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
                    if self.use_paged_cache:
                        # Trimming only releases block-table entries; no KV is copied.
                        if dead_prefix % cache.block_size:
                            raise RuntimeError("paged cache trimming must be block aligned; increase "
                                               "continuous_cache_capacity or disable trimming")
                        moved_bytes = 0
                    else:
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
            admitted_tokens, admitted_log_probs = self._continuous_prefill(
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
                selector=selector,
            )
            if align_decode_fronts:
                for admitted, target_row in zip(update.admitted, update.admitted_slots):
                    span_starts[target_row] = cache_position - prompt_lengths[admitted.request_id]

            decoded_tokens = {}
            decoded_log_probs = {}
            if survivor_count:
                survivor_ids = update.active_ids[:survivor_count]
                decode_input = torch.cat([next_tokens[request_id] for request_id in survivor_ids], dim=0)
                if self.use_paged_cache:
                    # Paged rows store their prompt compactly from column zero, so every row
                    # decodes at its own write position instead of behind a shared front.
                    active_rows = torch.arange(survivor_count, dtype=torch.long, device=device)
                    row_positions = write_positions[:survivor_count]
                    latest_position = int(row_positions.max())
                    if latest_position >= max_cache_len:
                        raise self._continuous_cache_exhaustion_error(max_cache_len)
                    cache_position = max(cache_position, latest_position + 1)
                    cache.set_active_rows(active_rows)
                    attention_mask[active_rows, row_positions] = 1
                    model_attention_mask = {"full_attention": None, "sliding_attention": None}
                    model_cache_position = row_positions
                    position_ids = row_positions.unsqueeze(1)
                else:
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
                    model_attention_mask = attention_mask[:survivor_count]
                    model_cache_position = torch.tensor([cache_position], dtype=torch.long, device=device)
                decode_start = self._profile_start(profile)
                output = self._call_model(
                    module,
                    decode_input,
                    attention_mask=model_attention_mask,
                    past_key_values=cache,
                    use_cache=True,
                    cache_position=model_cache_position,
                    position_ids=position_ids,
                )
                self._profile_end(profile, "decode_forward_ms", decode_start, count="num_decode_forwards")
                decoded, log_probs = selector(output.logits[:, -1, :])
                stats["decode_steps"] += 1
                decoded_tokens = dict(zip(survivor_ids, decoded.split(1, dim=0)))
                if log_probs is not None:
                    decoded_log_probs = dict(zip(survivor_ids, log_probs.split(1, dim=0)))
                for request_id in survivor_ids:
                    logical_positions[request_id] += 1

            next_tokens = decoded_tokens | admitted_tokens
            next_log_probs = decoded_log_probs | admitted_log_probs
            finished_ids = []
            for request_id in update.active_ids:
                token = next_tokens[request_id]
                responses[request_id].append(token)
                if self.return_log_probs:
                    response_log_probs[request_id].append(next_log_probs[request_id])
                if self._is_eos(token):
                    finished_ids.append(request_id)

            if survivor_count:
                if self.use_paged_cache:
                    write_positions[:survivor_count] += 1
                else:
                    cache_position += 1
            stats["peak_cache_length"] = max(stats["peak_cache_length"], cache_position)
            scheduler_start = self._profile_start(profile)
            update = scheduler.advance(finished_ids)
            self._profile_end(profile, "scheduler_overhead_ms", scheduler_start)

        stats["cache_memory_bytes"] = self._continuous_cache_memory_bytes(cache, attention_mask, write_positions)
        generation_end = self._profile_start(profile)
        post_processing_start = generation_end
        output = self._build_continuous_batch(original_request, responses, response_log_probs)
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
        if self.use_paged_cache:
            stats.update(self._paged_cache_stats(cache))
        self._last_continuous_stats = stats
        if profile is not None:
            self._finish_continuous_profile(profile, original_request, responses, max_batch_size, prompt_len,
                                            generation_end, post_processing_end)
            self._last_profile["generation_strategy"] = ("bucketed" if self.adaptive_prefill else
                                                         "aligned" if align_decode_fronts else "equal_width")
        return output

    @torch.no_grad()
    def _generate_continuous_graph(self, original_request, requests, sampling, max_batch_size, *, budgets,
                                   prompt_lengths, generation_config, profile):
        """Run continuous decoding with a fixed-capacity graph.

        Scheduler slots stay attached to physical cache rows for their whole
        lifetime. Retired rows are masked until a new prompt is prefetched into
        them, so the captured decode always receives the same batch shape and
        static tensor addresses.
        """
        module = self.engine.module
        prompt_len = requests[0].prompt_ids.shape[1]
        self._validate_continuous_graph_options(prompt_len, sampling, max_batch_size)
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
        model_dtype = next(module.parameters()).dtype
        selector = _TokenSelector(sampling, self._repetition_penalty(module, generation_config), max_batch_size,
                                  self.return_log_probs)
        scheduler = ContinuousBatchScheduler(max_batch_size, sampling.max_new_tokens)
        request_by_id = {}
        responses = {}
        # With return_log_probs, the log-prob of every token in responses, as [1, 1] tensors.
        response_log_probs = {}
        for request_id, request in enumerate(requests):
            scheduler.submit(ContinuousBatchRequest(request_id, max_new_tokens=budgets[request_id]))
            request_by_id[request_id] = request
            responses[request_id] = []
            response_log_probs[request_id] = []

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
        next_log_probs = {}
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
                admitted_tokens, admitted_log_probs = self._continuous_prefill(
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
                    selector=selector,
                )
                next_tokens.update(admitted_tokens)
                if self.use_paged_cache:
                    # Paged prefill stores the prompt compactly, so a row's decode front is
                    # its real length rather than the padded prompt width. Read it before the
                    # capture below repurposes the write positions.
                    for request_id, slot in zip(admitted_ids, admitted_slots):
                        write_positions[request_id] = int(static_write_positions[slot])
                next_log_probs.update(admitted_log_probs)
                self._check_continuous_state(state)
                # The eager prefill can re-allocate a parameter or buffer that the captured
                # buckets still read, so a changed signature drops their graphs on every rank.
                post_prefill_signature = self._graph_signature(
                    module,
                    max_batch_size,
                    max_cache_len,
                    device,
                    model_dtype,
                    extra=(state.ladder, self.use_paged_cache, self.paged_block_size, self.use_flashinfer_prefill,
                           self.use_flashinfer_decode))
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
            fi_positions = {}
            for request_id in decode_ids:
                slot = slot_by_request[request_id]
                position = write_positions[request_id]
                static_input[slot:slot + 1].copy_(next_tokens[request_id])
                if self.use_paged_cache:
                    # Paged rows are compact, so the row position is the write position.
                    static_position_ids[slot, 0] = position
                else:
                    static_position_ids[slot, 0] = static_attention[slot, :position].sum()
                static_attention[slot, position] = 1
                static_write_positions[slot] = position
                if self.use_flashinfer_decode:
                    fi_positions[slot] = position

            decoded_tokens = {}
            if decode_ids:
                highest_row = max(slot_by_request[request_id] for request_id in decode_ids) + 1
                bucket = self._decode_bucket(state, highest_row)
                if self.use_paged_cache:
                    # The paged decode passes a dict mask, so the dense causal mask is never
                    # read; only the dense path pays for it. The bucket captures one width,
                    # so the paged graph views follow that width.
                    cache.set_graph_mode(bucket.width)
                    self._paged_decode_step(cache, fi_positions)
                else:
                    self._update_static_causal_attention(static_attention, static_causal_attention)
                self._capture_bucket_if_needed(module, state, bucket, profile=profile)
                decode_start = self._profile_start(profile)
                decode_logits_all = self._run_bucket(module, cache, bucket, state.static_cache_position,
                                                     bucket.write_positions)
                self._profile_end(profile, "decode_forward_ms", decode_start, count="num_decode_forwards")
                decode_logits = torch.cat(
                    [decode_logits_all[slot_by_request[request_id], -1, :].unsqueeze(0) for request_id in decode_ids],
                    dim=0)
                # Only the repetition penalty reads the slots; copying them to the device every step costs time.
                decode_slots = None
                if selector.seen is not None:
                    decode_slots = torch.tensor([slot_by_request[request_id] for request_id in decode_ids],
                                                dtype=torch.long,
                                                device=device)
                decoded, log_probs = selector(decode_logits, decode_slots)
                for request_id, token in zip(decode_ids, decoded.split(1, dim=0)):
                    decoded_tokens[request_id] = token
                    write_positions[request_id] += 1
                if log_probs is not None:
                    next_log_probs.update(zip(decode_ids, log_probs.split(1, dim=0)))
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
                if self.return_log_probs:
                    response_log_probs[request_id].append(next_log_probs[request_id])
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
        output = self._build_continuous_batch(original_request, responses, response_log_probs)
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
        if self.use_paged_cache:
            stats.update(self._paged_cache_stats(cache))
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

    def _validate_continuous_graph_options(self, prompt_len, sampling, max_batch_size):
        if self.align_decode_fronts and not self.adaptive_prefill:
            raise ValueError("continuous graph capture does not support aligned decode fronts")
        if self.enable_cache_trimming:
            raise ValueError("continuous graph capture does not support cache trimming")
        if (self.continuous_cache_capacity is not None
                and self.continuous_cache_capacity < prompt_len + sampling.max_new_tokens):
            raise ValueError("continuous_cache_capacity must fit the prompt and all generated tokens")
        self._graph_capture_ladder(max_batch_size, self.graph_capture_batch_sizes)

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
        extra = (ladder, self.use_paged_cache, self.paged_block_size, self.use_flashinfer_prefill,
                 self.use_flashinfer_decode)
        signature = self._graph_signature(module, max_batch_size, max_cache_len, device, model_dtype, extra=extra)
        state = self._continuous_graph_state
        stale = state is None or state.signature != signature or not state.graphs_valid()
        if self._group_needs_capture(stale, module, device):
            # Free the stale cache and graph pool before allocating replacements. Every
            # capture group rebuilds when any of its ranks does, so the buckets the loop
            # captures below stay in step: a rank that kept its graphs while a peer
            # re-captured would replay a different number of collective forwards.
            self._continuous_graph_state = None
            state = None
            if self.use_paged_cache:
                cache = self._create_paged_cache(module, max_batch_size, max_cache_len, device, model_dtype)
                cache.enable_graph_safe()
            else:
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
        attention_mask = self._graph_attention_mask(bucket.causal_attention) if self.use_paged_cache \
            else bucket.causal_attention
        try:
            cache.set_write_position(write_position)
            if self.use_paged_cache:
                # The bucket capture reset the write-position view; re-issue the
                # paged plan/atom refresh against that view before the warmups.
                cache.prepare_decode_replay(state)
            bucket.graph, bucket.logits = self._capture_on_all_ranks(
                module,
                lambda: self._capture_continuous_graph(module, cache, bucket.input_ids, attention_mask, write_position,
                                                       cache_position, bucket.position_ids,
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
        # to a replay; only the launch overhead differs. A paged cache must leave graph
        # mode so its eager attention path builds atoms instead of replaying the
        # captured table.
        if self.use_paged_cache:
            cache.set_eager_mode()
        cache.set_write_position(write_position)
        output = self._call_model(
            module,
            bucket.input_ids,
            attention_mask=self._graph_attention_mask(bucket.causal_attention) if self.use_paged_cache \
                else bucket.causal_attention,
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
        # The group _sync_rng_across_tp shares the random state over, found the same way, so that its ranks
        # agree whether to capture.
        if self._tensor_parallel_size() > 1:
            capture_groups.append(self._tensor_parallel_groups().get_tensor_model_parallel_group())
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

    def _group_needs_capture(self, local_needs_capture, module=None, device=None):
        """Return whether any rank of the decode forward's process groups must capture again.

        Capture runs forwards that hold collectives, so a rank whose own state changed must
        not capture while its peers replay, and the group's maximum puts every rank on the
        same path. ``device`` is the device the rendezvous flag is reduced on; it must match
        the groups' backend, so the capture path passes the model device.
        """
        capture_groups = self._capture_groups(module)
        if not capture_groups:
            return local_needs_capture
        if device is None:
            device = get_accelerator().current_device_name()
        flag = torch.tensor(int(local_needs_capture), dtype=torch.int32, device=device)
        for group in capture_groups:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
        return bool(flag.item())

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
        if self.use_paged_cache:
            if self.align_decode_fronts or self.adaptive_prefill:
                raise ValueError("paged cache does not support aligned decode fronts yet")
            if self.enable_cache_trimming:
                raise ValueError("paged cache only supports block-aligned trimming")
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
                            selector=None):
        """Prefill the admitted requests into ``target_slots`` and pick their first tokens with ``selector``.

        Returns the first tokens and, with log-probs, their log-probs, keyed by request id.
        """
        if not update.admitted:
            return {}, {}

        if target_slots is None:
            target_slots = update.admitted_slots
        if len(target_slots) != len(update.admitted):
            raise ValueError("continuous prefill needs one target slot per admitted request")
        if not align_decode_fronts:
            admitted_ids = tuple(request.request_id for request in update.admitted)
            if self.use_paged_cache and self.enable_paged_prefill:
                return self._paged_prefill(module,
                                           cache,
                                           request_by_id,
                                           admitted_ids,
                                           target_slots,
                                           attention_mask,
                                           write_positions,
                                           device,
                                           profile=profile,
                                           sampling=sampling,
                                           selector=selector)
            prompt_ids = torch.cat([request_by_id[request_id].prompt_ids for request_id in admitted_ids], dim=0)
            prompt_attention = torch.cat(
                [request_by_id[request_id].prompt_attention_mask for request_id in admitted_ids], dim=0)
            prompt_len = prompt_ids.shape[1]
            prefill_start = self._profile_start(profile)
            prefill_tokens, prefill_log_probs, prefill_cache = self._continuous_prefill_cache(
                module,
                static_cache_type,
                prompt_ids,
                prompt_attention,
                model_dtype,
                device,
                sampling,
                selector,
                torch.tensor(target_slots, dtype=torch.long, device=device),
            )
            self._profile_end(profile, "prefill_forward_ms", prefill_start, count="num_prefill_forwards")
            cache_copy_start = self._profile_start(profile)
            if self.use_paged_cache:
                # The paged row starts at column zero: padding is dropped and the K/V is
                # written straight into the row's blocks, so no dense columns are reserved.
                # Size each row once, then copy every layer through that same table.
                for source_row, target_row in enumerate(target_slots):
                    valid = prompt_attention[source_row].bool()
                    valid_len = int(valid.sum())
                    cache.prepare_row(target_row, valid_len)
                    for layer_idx in range(self._cache_layer_count(prefill_cache)):
                        prefill_keys, prefill_values = self._cache_layer_tensors(prefill_cache, layer_idx)
                        cache.copy_from_dense(layer_idx,
                                              prefill_keys[source_row],
                                              prefill_values[source_row],
                                              target_row,
                                              valid,
                                              prepared=True)
                    attention_mask[target_row].zero_()
                    attention_mask[target_row, :valid_len] = 1
                    write_positions[target_row] = valid_len
            else:
                cache_start = cache_position - prompt_len
                if cache_start < 0:
                    raise ValueError("continuous batching prompt does not fit behind the decode front")
                for layer_idx in range(self._cache_layer_count(prefill_cache)):
                    prefill_keys, prefill_values = self._cache_layer_tensors(prefill_cache, layer_idx)
                    target_layer = self._continuous_cache_layer(cache, layer_idx, prefill_keys, prefill_values,
                                                                attention_mask.shape[0])
                    for source_row, target_row in enumerate(target_slots):
                        target_layer.keys[target_row, :, cache_start:cache_position].copy_(prefill_keys[source_row])
                        target_layer.values[target_row, :,
                                            cache_start:cache_position].copy_(prefill_values[source_row])
                for source_row, target_row in enumerate(target_slots):
                    attention_mask[target_row, cache_start:cache_position].copy_(prompt_attention[source_row])
                    write_positions[target_row] = cache_position
            self._profile_end(profile, "cache_management_overhead_ms", cache_copy_start)
            admitted_log_probs = ({} if prefill_log_probs is None else dict(
                zip(admitted_ids, prefill_log_probs.split(1, dim=0))))
            return dict(zip(admitted_ids, prefill_tokens.split(1, dim=0))), admitted_log_probs

        admitted_tokens = {}
        admitted_log_probs = {}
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
            history = []
            for source_row, row in enumerate(bucket):
                item, _ = admitted[row]
                request = request_by_id[item.request_id]
                length = prompt_lengths[item.request_id]
                prompt_ids[source_row, -length:] = request.prompt_ids[0, request.prompt_attention_mask[0].bool()]
                prompt_attention[source_row, -length:] = 1
                history.append(request)
            prefill_start = self._profile_start(profile)
            prefill_tokens, prefill_log_probs, prefill_cache = self._continuous_prefill_cache(
                module,
                static_cache_type,
                prompt_ids,
                prompt_attention,
                model_dtype,
                device,
                sampling,
                selector,
                torch.tensor([admitted[row][1] for row in bucket], dtype=torch.long, device=device),
                # Trimming the model input must not trim the repetition-penalty history.
                history_ids=torch.cat([request.prompt_ids for request in history], dim=0),
                history_mask=torch.cat([request.prompt_attention_mask for request in history], dim=0))
            self._profile_end(profile, "prefill_forward_ms", prefill_start, count="num_prefill_forwards")
            cache_copy_start = self._profile_start(profile)
            for source_row, row in enumerate(bucket):
                item, target_row = admitted[row]
                length = prompt_lengths[item.request_id]
                cache_start = cache_position - length
                if cache_start < 0:
                    raise ValueError("continuous batching prompt does not fit behind the decode front")
                admitted_tokens[item.request_id] = prefill_tokens[source_row:source_row + 1]
                if prefill_log_probs is not None:
                    admitted_log_probs[item.request_id] = prefill_log_probs[source_row:source_row + 1]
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
        return admitted_tokens, admitted_log_probs

    @staticmethod
    def _continuous_cache_memory_bytes(cache, attention_mask, write_positions):
        # Eager and graph decoding report the same quantity: the KV cache plus the per-row metadata that
        # tracks it. Graph-only staging buffers are not counted.
        return cache.memory_bytes() + attention_mask.nbytes + write_positions.nbytes

    def _create_paged_cache(self, module, max_batch_size, max_cache_len, device, model_dtype):
        """Build the block-table cache both continuous paths share."""
        from deepspeed.runtime.rollout.paged_cache import PagedAttentionCache
        return PagedAttentionCache(
            module.config,
            batch_size=max_batch_size,
            max_cache_len=max_cache_len,
            device=device,
            dtype=model_dtype,
            block_size=self.paged_block_size,
            use_flashinfer_prefill=self.use_flashinfer_prefill,
            use_flashinfer_decode=self.use_flashinfer_decode,
        )

    @staticmethod
    def _paged_cache_stats(cache):
        return {
            "paged_block_size": cache.block_size,
            "blocks_in_use": cache.blocks_in_use,
            "block_utilization": cache.blocks_in_use / cache.block_ids.numel(),
            "prefix_reuse_blocks": cache.prefix_reuse_blocks,
            "prefix_reuse_tokens": cache.prefix_reuse_tokens,
        }

    @staticmethod
    def _prefix_block_hashes(prompt_ids, block_size):
        """Hash complete prompt blocks, chained so a match implies the same prefix."""
        ids = prompt_ids[0].tolist()
        hashes = []
        parent = b""
        for start in range(0, len(ids) - block_size + 1, block_size):
            tokens = b"".join(
                int(token).to_bytes(4, "little", signed=False) for token in ids[start:start + block_size])
            parent = hashlib.blake2b(parent + tokens, digest_size=16).digest()
            hashes.append(parent)
        return hashes

    def _paged_prefill(self,
                       module,
                       cache,
                       request_by_id,
                       admitted_ids,
                       target_slots,
                       attention_mask,
                       write_positions,
                       device,
                       profile=None,
                       sampling=None,
                       selector=None):
        """Prefill prompts directly into the paged KV cache, one request at a time.

        A request's prompt is stripped of its left padding and fed to the model in one
        forward. The paged cache stores the K/V at compact columns 0..prompt_len and the
        blocked attention kernel applies the causal mask, so there is no dense prefill
        cache and no prefill-to-paged copy.
        """
        from deepspeed.runtime.rollout.paged_cache import PagedAttentionCache
        if not isinstance(cache, PagedAttentionCache):
            raise TypeError("paged prefill requires a PagedAttentionCache")
        cache.set_eager_mode()
        paged_attention = {"full_attention": None, "sliding_attention": None}
        tokens = {}
        for request_id, target_slot in zip(admitted_ids, target_slots):
            request = request_by_id[request_id]
            valid = request.prompt_attention_mask[0].bool()
            prompt_ids = request.prompt_ids[:, valid]
            prompt_len = prompt_ids.shape[1]
            prefix_enabled = self.enable_prefix_reuse and not cache.graph_safe
            start = 0
            prompt_hashes = []
            if prefix_enabled:
                prompt_hashes = self._prefix_block_hashes(prompt_ids, cache.block_size)
                # Keep at least one query token so the suffix forward produces the logits
                # for the first response token.
                reusable = min(len(prompt_hashes), max(prompt_len - 1, 0) // cache.block_size)
                reused = cache.prepare_prefix(prompt_hashes[:reusable], target_slot)
                start = reused * cache.block_size
                cache.prefix_reuse_blocks += reused
                cache.prefix_reuse_tokens += start
            elif not cache.graph_safe:
                cache.clear_row(target_slot)
            write_positions[target_slot] = start
            cache.set_write_position(write_positions)
            cache.set_active_rows([target_slot])
            position_ids = torch.arange(start, prompt_len, device=device).unsqueeze(0)
            forward_start = self._profile_start(profile)
            output = self._call_model(
                module,
                prompt_ids[:, start:],
                attention_mask=paged_attention,
                past_key_values=cache,
                use_cache=True,
                cache_position=position_ids[0],
                position_ids=position_ids,
                **self._last_logits_kwargs(module),
            )
            self._profile_end(profile, "prefill_forward_ms", forward_start, count="num_prefill_forwards")
            if prefix_enabled:
                cache.register_prefix(prompt_hashes, target_slot, len(prompt_hashes))
            if selector is None:
                selector = _TokenSelector(sampling, self._repetition_penalty(module), cache.max_batch_size,
                                          self.return_log_probs)
            first_token, _ = selector.first(output.logits[:, -1, :],
                                            prompt_ids,
                                            rows=torch.tensor([target_slot], dtype=torch.long, device=device))
            attention_mask[target_slot].zero_()
            attention_mask[target_slot, :prompt_len] = 1
            write_positions[target_slot] = prompt_len
            tokens[request_id] = first_token
        return tokens, {}

    def _paged_decode_step(self, cache, fi_positions):
        """Refresh the paged decode metadata just before a capture or replay.

        FlashInfer decode re-plans from host write positions (one small block-table read,
        then pinned host-to-device copies before the replay); the atom path recomputes the
        device-side atom length fields.
        """
        if self.use_flashinfer_decode and fi_positions is not None:
            cache.plan_flashinfer_decode(fi_positions)
        else:
            cache.update_graph_atoms()

    def _graph_attention_mask(self, static_causal_attention):
        """Paged decode passes a dict mask so Qwen skips the dense causal-mask build."""
        if self.use_paged_cache:
            return {"full_attention": None, "sliding_attention": None}
        return static_causal_attention

    @staticmethod
    def _reset_graph_write_pos(write_pos, row_fronts, prompt_len):
        """Point the captured decode at the column each row writes next.

        The dense layout shares one column per step; paged rows are compact, so every
        row keeps its own front.
        """
        if row_fronts is None:
            write_pos.fill_(prompt_len)
        else:
            write_pos.copy_(row_fronts)

    @staticmethod
    def _flashinfer_positions(fi_fronts, step):
        """Rows that decode this step, mapped to the column of the token just written."""
        if fi_fronts is None:
            return {}
        return {row: front + step for row, front in enumerate(fi_fronts)}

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
                                  selector,
                                  rows,
                                  history_ids=None,
                                  history_mask=None):
        """Prefill ``prompt_ids`` and pick the first tokens of cache ``rows``, starting their penalty history from
        ``history_ids`` (the prompts by default). Returns the tokens, their log-probs or ``None``, and the cache."""
        if history_ids is None:
            history_ids, history_mask = prompt_ids, prompt_attention
        position_ids = self._prefill_position_ids(prompt_attention)
        if getattr(module, "_supports_cache_class", None) is None:
            select_from_logits = self.adaptive_prefill or self.return_log_probs or selector.repetition_penalty != 1.0
            pad_token_id = self.tokenizer.pad_token_id
            if pad_token_id is None:
                pad_token_id = self.tokenizer.eos_token_id
            # The selector picks the token itself when it keeps a penalty history or records log-probs. It reads the
            # logits as the forward returns them: generate()'s processors run later, and some Transformers releases
            # (4.38, 4.39) apply the penalty in place to the tensor that output_logits returns.
            last_logits = []
            handle = module.register_forward_hook(lambda _module, _args, output: last_logits.append(
                output.logits[:, -1, :].float().clone())) if select_from_logits else None
            try:
                prefill_output = module.generate(
                    prompt_ids,
                    attention_mask=prompt_attention,
                    position_ids=position_ids,
                    max_new_tokens=1,
                    eos_token_id=None,
                    pad_token_id=pad_token_id,
                    return_dict_in_generate=True,
                    **self._hf_sampling_kwargs(sampling),
                )
            finally:
                if handle is not None:
                    handle.remove()
            prefill_cache = prefill_output.past_key_values
            if not select_from_logits:
                return prefill_output.sequences[:, -1:], None, prefill_cache
            logits = last_logits[-1]
            # generate() has sampled each first token, with its own penalty over the untrimmed prompt; taking it keeps
            # the random stream generate()'s. Adaptive prefill may trim the prompt, but decodes greedily.
            picked = None if self.adaptive_prefill else prefill_output.sequences[:, -1:]
        else:
            picked = None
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
        next_tokens, log_probs = selector.first(logits, history_ids, history_mask, rows, picked)
        return next_tokens, log_probs, prefill_cache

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

    def _build_continuous_batch(self, request, responses, response_log_probs=None):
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
        response_lengths = torch.tensor([response.shape[1] for response in response_ids],
                                        dtype=torch.long,
                                        device=input_ids.device)
        # A row retires on its first EOS id or at its budget, so only a row that ends in an EOS id stopped.
        eos_token_ids = set(self._eos_token_ids())
        finish_reasons = torch.tensor([
            int(FinishState.EXIT)
            if response.shape[1] and int(response[0, -1]) in eos_token_ids else int(FinishState.TRUNCATED)
            for response in response_ids
        ],
                                      dtype=torch.long,
                                      device=input_ids.device)
        rollout_log_probs = None
        if self.return_log_probs:
            rollout_log_probs = torch.zeros((len(response_ids), max_response_len), device=input_ids.device)
            for index in range(len(response_ids)):
                if response_log_probs[index]:
                    row = torch.cat(response_log_probs[index], dim=1)
                    rollout_log_probs[index, :row.shape[1]] = row[0].float()
        return RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            response_start_idx=torch.full((request.prompt_ids.shape[0], ),
                                          response_start,
                                          dtype=torch.long,
                                          device=input_ids.device),
            rollout_log_probs=rollout_log_probs,
            response_lengths=response_lengths,
            finish_reasons=finish_reasons,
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
    def _finish_responses(output_ids, response_start, eos_token_id, pad_token_id, max_new_tokens):
        """End each response at its first EOS id, which it keeps, or after ``max_new_tokens`` tokens.

        ``max_new_tokens`` is one limit or a ``[rows]`` tensor of limits. Returns ``output_ids`` with every position
        past a row's end padded, the response attention mask, and each row's length and :class:`FinishState`. A row's
        tokens are counted, not compared with the pad id, so a generated token equal to the pad id stays.
        """
        response_ids = output_ids[:, response_start:]
        rows, width = response_ids.shape
        device = response_ids.device
        limits = torch.as_tensor(max_new_tokens, dtype=torch.long, device=device).expand(rows).clamp(max=width)
        stopped = torch.zeros(rows, dtype=torch.bool, device=device)
        lengths = limits.clone()
        if eos_token_id is not None and width:
            eos_ids = torch.as_tensor(eos_token_id, device=device, dtype=response_ids.dtype).flatten()
            is_eos = (response_ids.unsqueeze(-1) == eos_ids).any(dim=-1)
            eos_length = is_eos.long().argmax(dim=-1) + 1
            stopped = is_eos.any(dim=-1) & (eos_length <= limits)
            lengths = torch.where(stopped, eos_length, limits)
        response_attn = (torch.arange(width, device=device).unsqueeze(0) < lengths.unsqueeze(1)).long()
        output_ids = output_ids.clone()
        output_ids[:, response_start:].masked_fill_(response_attn == 0, pad_token_id)
        finish_reasons = torch.full_like(lengths,
                                         int(FinishState.TRUNCATED)).masked_fill_(stopped, int(FinishState.EXIT))
        return output_ids, response_attn, lengths, finish_reasons

    # ------------------------------------------------------------------
    # Graph capture decode loop (greedy only)
    # ------------------------------------------------------------------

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

    def _generate_graph(self, prompt_ids, prompt_attn, max_new_tokens, module, device, sampling):
        """Decode with DeepSpeedStaticCache + graph capture, greedy or sampled per ``sampling``.

        One replay runs a whole decode step: the forward, the choice of the next
        token, and the update of the position, attention mask and output buffer.
        Every row decodes up to ``max_new_tokens``, as in ``generate()``; the caller
        cuts each row to its budget. Returns the prompt and response ids, and with
        ``return_log_probs`` the log-prob of each response token.
        """
        from transformers import StaticCache
        from deepspeed.utils.static_cache import DSStaticGDNSlot

        if getattr(module.config, "_attn_implementation", None) == "flash_attention_2":
            raise ValueError("graph capture does not support flash_attention_2")

        batch_size = prompt_ids.shape[0]
        prompt_len = prompt_ids.shape[1]
        max_len = prompt_len + max_new_tokens
        text_config = getattr(module.config, "text_config", module.config)
        max_positions = getattr(text_config, "max_position_embeddings", None)
        if isinstance(max_positions, int) and max_len > max_positions:
            # generate() warns, rather than fails, when a batch passes the model's maximum length; match it.
            logger.warning_once(
                "This is a friendly reminder - the current text generation call will exceed the model's predefined "
                f"maximum length ({max_positions}). Depending on the model, you may observe exceptions, performance "
                "degradation, or nothing at all.")
        eos_token_ids = self._eos_token_ids()
        eos_ids = torch.tensor(eos_token_ids, dtype=torch.long, device=device) if eos_token_ids else None
        model_dtype = next(module.parameters()).dtype
        repetition_penalty = self._repetition_penalty(module)
        # The prefill's first token is penalized over the whole prompt; each replay then penalizes
        # with _graph_repetition_penalty, so the selector captured in the graph keeps no history.
        first_selector = _TokenSelector(sampling, repetition_penalty, batch_size, self.return_log_probs)
        select_next_tokens = _TokenSelector(sampling, return_log_probs=self.return_log_probs)

        # Hybrid models take a per-type mask dict (GDN must see None; a 2D
        # mask corrupts its conv-state init); standard models take a tensor.
        is_hybrid = "linear_attention" in (getattr(getattr(module.config, "text_config", module.config), "layer_types",
                                                   None) or [])
        # The b=1 step kernel picks the greedy token without a repetition penalty and leaves
        # no logits to record log-probs from; every other decode setup picks it with
        # PyTorch ops inside the graph. Paged rows also keep the PyTorch step: their
        # compact front and host-side FlashInfer plan do not match the step kernel's
        # padded token-buffer indexing.
        use_step_kernel = (batch_size == 1 and sampling.temperature <= 0.0 and repetition_penalty == 1.0
                           and not self.return_log_probs and not self.use_paged_cache)
        state = self._get_static_graph_state(module, batch_size, max_len, device, model_dtype, is_hybrid,
                                             use_step_kernel, sampling, repetition_penalty, eos_ids)
        use_step_kernel = self._normalize_use_step_kernel(use_step_kernel, state.cache)

        def run_prefill(cache):
            prefill_mask = {"full_attention": None, "linear_attention": None} if is_hybrid else prompt_attn
            # Paged rows are stored compactly, with the left padding dropped, so their
            # prefill must use mask-derived positions as well: the model's default
            # arange(prompt_len) rotates the real tokens as if the padding were still in
            # front of them, and the compact decode front would then sit one padding-length
            # short of the last prompt position. The dense layout keeps the padding in its
            # columns, so it keeps the padded positions.
            prefill_kwargs = {} if not self.use_paged_cache else {
                "position_ids": self._prefill_position_ids(prompt_attn)
            }
            return module(
                prompt_ids,
                attention_mask=prefill_mask,
                past_key_values=cache,
                use_cache=True,
                # explicit position tensors: HF derives them from the cache
                # otherwise, which D2H-syncs and aborts stream capture on some
                # model/cache combinations (reproduced with LLaMA + StaticCache)
                cache_position=torch.arange(prompt_len, device=device),
                **prefill_kwargs,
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
        next_token, first_log_probs = first_selector.first(prefill_out.logits[:, -1, :], prompt_ids, prompt_attn)
        if max_new_tokens == 1:
            return torch.cat([prompt_ids, next_token], dim=1), first_log_probs

        # Prompt tokens the repetition penalty counts, as _TokenSelector.start does.
        penalized_prompt = prompt_attn.bool() if self._repetition_penalty_ignores_padding() else True

        # Copy prefill KV into the decode cache.
        ds_cache = state.cache
        row_fronts = None
        if self.use_paged_cache:
            # Paged rows are compact: the prompt is written at column zero with its
            # padding dropped, so a row's decode front is its real prompt length.
            for row in range(batch_size):
                valid = prompt_attn[row].bool()
                ds_cache.prepare_row(row, int(valid.sum()))
                for layer_idx in range(self._cache_layer_count(prefill_cache)):
                    hf_keys, hf_values = self._cache_layer_tensors(prefill_cache, layer_idx)
                    # The prefill cache is sized to the whole decode span; only the
                    # prompt columns hold real KV.
                    ds_cache.copy_from_dense(layer_idx,
                                             hf_keys[row][:, :prompt_len],
                                             hf_values[row][:, :prompt_len],
                                             row,
                                             valid,
                                             prepared=True)
            row_fronts = state.write_position.clone()
        else:
            # Linear-attention (GDN) slots are bound to the retained prefill cache's
            # HF slot objects, whose state management is already cudagraph-safe by
            # construction, so the prefill above already wrote their state.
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

        def load_decode_inputs():
            # Paged rows decode at their own compact front; the dense layout shares one
            # column per step.
            if self.use_paged_cache:
                self._reset_graph_write_pos(state.write_position, row_fronts, prompt_len)
            else:
                state.write_position.fill_(prompt_len)
            state.static_input.copy_(next_token)
            # The token buffer is in padded response coordinates, independent of
            # the paged cache's compact write position.
            state.output_position.fill_(prompt_len)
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
            if state.log_probs is not None:
                state.log_probs.zero_()
                state.log_probs[:, prompt_len] = first_log_probs.view(-1)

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
        log_probs = state.log_probs[:, prompt_len:output_len].clone() if state.log_probs is not None else None
        return state.token_buffer[:, :output_len].clone(), log_probs

    @staticmethod
    def _prepare_decode_replay(state):
        """Run optional cache/backend planning immediately before Graph replay."""
        if getattr(state.cache, "supports_prepare_decode_replay", False):
            prepare_replay = getattr(state.cache, "prepare_decode_replay", None)
            if prepare_replay is not None:
                prepare_replay(state)

    @staticmethod
    def _graph_repetition_penalty(logits, token_ids, penalized, repetition_penalty):
        """Penalize the tokens of ``token_ids`` marked in ``penalized``, as ``_TokenSelector`` does.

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
        if self._group_needs_capture(stale, module):
            # Free the stale cache and graph pool before allocating replacements.
            self._static_graph_state = None
            state = None
            if self.use_paged_cache:
                # The paged pool is allocated with the cache, so the captured decode
                # addresses every row through its block table.
                cache = self._create_paged_cache(module, batch_size, max_len, device, model_dtype)
                cache.enable_graph_safe()
                cache.set_graph_mode()
            else:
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
                output_position=torch.zeros(batch_size, dtype=torch.long, device=device),
                static_input=torch.zeros(batch_size, 1, dtype=torch.long, device=device),
                # Full-width causal mask for the full-attention layers; each step
                # reveals the position of its output token in place (graph-replay safe).
                static_attention=torch.zeros(batch_size, 1, 1, max_len, dtype=torch.bool, device=device),
                # Prompt and generated tokens; each step writes its output token one position ahead.
                token_buffer=torch.zeros(batch_size, max_len, dtype=torch.long, device=device),
                penalized_tokens=torch.zeros(batch_size, max_len, dtype=torch.bool, device=device),
                finished=torch.zeros(batch_size, dtype=torch.bool, device=device),
                eos_ids=eos_ids,
                log_probs=(torch.zeros(batch_size, max_len, dtype=torch.float32, device=device)
                           if self.return_log_probs else None),
            )
            self._static_graph_state = state

        # Resetting the GDN slots also resets the prefill cache they are bound to.
        state.cache.reset()
        if self.use_paged_cache:
            # reset() returns the cache to eager mode; this decode path always replays
            # a full-batch graph, so restore the graph views after the reset.
            state.cache.set_graph_mode()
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
                            None if eos_ids is None else tuple(eos_ids.tolist()), self.return_log_probs)
        cache_signature = cache.graph_signature_extra() if cache is not None else ()
        return self._graph_signature(module, batch_size, max_len, device, model_dtype,
                                     extra=cache_signature) + (decode_signature, )

    def _static_decode_step(self, module, state, model_dtype, device, is_hybrid, use_step_kernel, select_next_tokens,
                            repetition_penalty, eos_ids):
        """Return the decode step that ``_capture_static_graph`` captures for ``state``."""
        batch_size = state.static_input.shape[0]
        ds_cache = state.cache
        write_pos = state.write_position
        output_position = getattr(state, "output_position", write_pos)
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

            if self.use_paged_cache:
                # The paged decode passes a dict mask, so the model skips the dense
                # causal-mask build entirely.
                decode_mask = self._graph_attention_mask(static_attn)
            else:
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
                next_token, token_log_probs = select_next_tokens(logits)
                static_token.copy_(next_token)
                write_pos.add_(1)
                # The output token is the next step's input. Its buffer position
                # is the padded response column, which differs from the compact
                # paged cache position when the prompt was left-padded.
                output_position.add_(1)
                next_pos = output_position.unsqueeze(1)
                token_buffer.scatter_(1, next_pos, next_token)
                if state.log_probs is not None:
                    state.log_probs.scatter_(1, next_pos, token_log_probs.float())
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
        output_position = getattr(state, "output_position", write_pos)
        start_output_pos = output_position.clone()

        try:
            with _disable_autocast_weight_cache():

                # Warmup on side stream. Each step advances the position, so every
                # warmup starts from the prompt to stay inside the cache.

                s = get_accelerator().Stream()
                s.wait_stream(get_accelerator().current_stream())
                with get_accelerator().stream(s):
                    for _ in range(3):
                        write_pos.copy_(start_pos)
                        output_position.copy_(start_output_pos)
                        decode_step()
                get_accelerator().current_stream().wait_stream(s)
                write_pos.copy_(start_pos)
                output_position.copy_(start_output_pos)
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
        relying on callers to remember refresh_weights().

        Finish the previous batch before writing weights. Order writes,
        refresh and the next generate() on every participating rank. If
        refresh fails, correct the failure and retry sync_weights() first.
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
        self._continuous_graph_state = None
        self._static_graph_state = None
