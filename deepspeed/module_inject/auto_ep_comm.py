# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Selectable transports for the AutoEP expert all-to-all.

The dispatch and combine collectives are the largest single cost in an AutoEP
step, and a measured replay of real routing on 16 H100s across two nodes put
the collective path at 195.8 ms of payload all-to-all per step against DeepEP's
86.3 ms. This module is what lets that be switched without the MoE layer
knowing which transport it is using.

Selection lives in the ``expert_parallel`` section of the DeepSpeed config and
defaults to the collective path, so a job that sets nothing behaves exactly as
before::

    "expert_parallel": {"comm_backend": "comm"}      # default
    "expert_parallel": {"comm_backend": "deepep"}

A backend is asked for once per layer and reused, because DeepEP's buffers are
sized at construction and are expensive to rebuild.
"""

from __future__ import annotations

import contextlib
import itertools
import weakref

import torch

from deepspeed.utils import logger

# Names the transport, not the library behind it: the default path goes through
# deepspeed.comm, which is NCCL on CUDA but not on every accelerator.
COMM_BACKEND = "comm"
# Names the library, not its version: v2 is the only path implemented, and
# nothing about the name would have to change if that ever grew.
DEEPEP_BACKEND = "deepep"
AVAILABLE_BACKENDS = (COMM_BACKEND, DEEPEP_BACKEND)
# GIN, and so DeepEP, does not exist in any form below this NCCL version.
NCCL_GIN_MIN_VERSION = (2, 30, 4)
# The config's comm_num_sm default. The collective and the expert GEMM share
# SMs, so this trades one against the other; timing whole steps on 16 H100s
# across two nodes put the median at 265.4 ms for 12 SMs against 297.9 ms for
# 8, with larger budgets slower again.
DEFAULT_COMM_SMS = 12


def _qps_for_sms(num_sms: int, qp_margin: int) -> int:
    """Queue pairs to reserve for a given SM count.

    One per SM plus a margin for the control path. This is deliberately smaller
    than DeepEP's automatic choice, which assumes it is the only thing on the
    fabric: in a training step ZeRO and the data-parallel groups have already
    taken their share, and asking for DeepEP's default exhausts them.
    """
    return num_sms + qp_margin


# DeepEP's dispatch kernel takes bfloat16 rows, or an fp8 pair this backend
# does not build. Anything else reaches an assertion inside the kernel, and the
# buffer is sized in bfloat16 elements besides.
SUPPORTED_DTYPES = (torch.bfloat16, )


def assert_dtype_supported(dtype: torch.dtype) -> None:
    """Reject dtypes DeepEP's kernels cannot dispatch."""
    if dtype not in SUPPORTED_DTYPES:
        raise TypeError(f'comm_backend="{DEEPEP_BACKEND}" does not support {dtype}: DeepEP\'s dispatch kernel '
                        'handles bfloat16 only. Train in bfloat16, or set comm_backend="comm" to use the '
                        "default all-to-all, which has no such restriction.")


# Live shared buffers, keyed by everything that has to match for two layers to
# use the same one. Entries leave when their last holder releases them.
_SHARED_EXCHANGES: dict = {}

_SCOPE_COUNTER = itertools.count()


def new_exchange_scope() -> int:
    """A fresh sharing scope, normally one per model AutoEP converts.

    Layers sharing a scope share a buffer. Two models do not, even on one
    expert-parallel group with identical geometry: they are driven
    independently, so one DeepEP communication context between them would
    couple schedules that nothing forces to agree. Reinforcement learning
    puts an actor and a frozen reference model in exactly that position. The
    cost of keeping them apart is one more buffer, against a ceiling of 27.

    Every rank converts the same models in the same order, so a scope number
    means the same thing on all of them.
    """
    return next(_SCOPE_COUNTER)


def _exchange_key(scope: int, ep_group, num_experts: int, top_k: int, hidden_size: int, num_max_tokens_per_rank: int,
                  num_sms: int, qp_margin: int) -> tuple:
    """Everything two layers must agree on to share one buffer.

    Capacity, hidden size and top-k size the buffer itself; the queue-pair
    budget is fixed at construction; the group decides the topology; and the
    expert count and SM budget are passed to every dispatch, so a layer that
    disagreed on either would drive the shared buffer differently. The scope
    is not about the buffer's shape at all: it is who is allowed to share it.
    """
    return (scope, ep_group, num_experts, top_k, hidden_size, num_max_tokens_per_rank, num_sms, qp_margin)


def shared_exchange(scope: int,
                    ep_group,
                    num_experts: int,
                    top_k: int,
                    hidden_size: int,
                    num_max_tokens_per_rank: int,
                    num_sms: int = DEFAULT_COMM_SMS,
                    qp_margin: int = 4) -> "DeepEPExchange":
    """The buffer for this scope and geometry, building it on first ask.

    Collective on construction, and every rank asks in the same order because
    they run the same layers of the same model, so a hit on one rank is a hit
    on all of them.
    """
    key = _exchange_key(scope, ep_group, num_experts, top_k, hidden_size, num_max_tokens_per_rank, num_sms, qp_margin)
    exchange = _SHARED_EXCHANGES.get(key)
    if exchange is None:
        exchange = DeepEPExchange(
            scope=scope,
            ep_group=ep_group,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_sms=num_sms,
            qp_margin=qp_margin,
        )
        _SHARED_EXCHANGES[key] = exchange
    exchange.holders += 1
    return exchange


def destroy_exchanges(module) -> None:
    """Release the DeepEP buffers held by the AutoEP layers under ``module``.

    Collective, and ordered by the module tree, which every rank walks the same
    way. Scoped to one module rather than to the process because several
    engines can exist at once, and each holds buffers no other engine shares.
    Worth calling at the end of training: the buffers ask DeepEP not to
    reclaim them, so nothing else will.
    """
    for submodule in module.modules():
        exchange = getattr(submodule, "_deepep_exchange", None)
        if exchange is not None:
            exchange.release()
            submodule._deepep_exchange = None


def _import_deep_ep():
    """Import DeepEP, explaining the environment it needs when it is absent.

    DeepEP is an optional dependency with prerequisites a cluster either meets
    or does not, and the failures it produces otherwise are opaque: a missing
    GIN-capable NCCL surfaces as an assertion inside buffer construction rather
    than as anything naming NCCL. Since this backend is only ever reached by
    explicit opt-in, the person who opted in is the one who can act on this.
    """
    try:
        import deep_ep
    except ImportError as error:
        raise ImportError(
            f'comm_backend="{DEEPEP_BACKEND}" requires the deep_ep package, which is not installed. It also '
            "requires NCCL 2.30.4 or newer built with GIN support: the transport is unavailable below that "
            'version regardless of the network. Set comm_backend="comm" to use the default all-to-all, which '
            "has no such requirement.") from error

    nccl_version = _nccl_version()
    if nccl_version is not None and nccl_version < NCCL_GIN_MIN_VERSION:
        installed = ".".join(str(part) for part in nccl_version)
        minimum = ".".join(str(part) for part in NCCL_GIN_MIN_VERSION)
        # A warning, not an error: DeepEP links its own NCCL, which can satisfy
        # GIN even when torch reports an older one.
        logger.warning(
            f"torch reports NCCL {installed}, older than the {minimum} that GIN requires. DeepEP links its own "
            "NCCL, so this is only a problem if it also resolves to the older one; a failure inside buffer "
            'construction is the symptom. Set comm_backend="comm" to fall back to the default all-to-all.')
    return deep_ep


def _nccl_version() -> tuple[int, ...] | None:
    """The NCCL version torch is linked against, or None if unknowable."""
    try:
        return tuple(torch.cuda.nccl.version())  #ignore-cuda
    except Exception:
        # Not being able to tell is not a reason to block a run that might work.
        return None


class DeepEPExchange:
    """Wraps a DeepEP v2 ``ElasticBuffer``, shared by the layers that fit it.

    Only v2 is supported. The legacy v1 ``Buffer`` moves data over NVSHMEM and
    IBGDA instead of NCCL, which needs either the NVreg_EnableStreamMemOPs
    driver parameter or the GDRCopy device, and it reports markedly lower
    internode bandwidth -- the case this backend exists to improve.

    DeepEP has no separate backward entry points. The gradient of a combine is
    a dispatch and the gradient of a dispatch is a combine, both replayed
    against the handle the forward dispatch produced, so the handle has to
    survive from forward to backward.

    Build these through :func:`shared_exchange` rather than directly. A buffer
    reserves fabric resources that are scarce and, unlike device memory, are
    not reported anywhere, so one per MoE layer is both wasteful and a ceiling
    on depth: on 32 H100s across four nodes the twenty-eighth buffer fails
    inside ``ncclDevCommCreate``, which no forty-eight-layer model can survive.
    """

    def __init__(self,
                 scope: int,
                 ep_group,
                 num_experts: int,
                 top_k: int,
                 hidden_size: int,
                 num_max_tokens_per_rank: int,
                 num_sms: int = DEFAULT_COMM_SMS,
                 qp_margin: int = 4):
        deep_ep = _import_deep_ep()

        self.deep_ep = deep_ep
        # Left automatic, DeepEP claims 65 to 129 queue pairs; see
        # _qps_for_sms for why that's too many here.
        self.buffer = deep_ep.ElasticBuffer(
            ep_group,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            hidden=hidden_size,
            num_topk=top_k,
            use_fp8_dispatch=False,
            num_allocated_qps=_qps_for_sms(num_sms, qp_margin),
            # Required once the EP group spans nodes: it splits the ranks into
            # an NVLink domain and an RDMA domain rather than assuming a single
            # flat NVLink domain.
            allow_hybrid_mode=True,
            explicitly_destroy=True,
        )
        self.key = _exchange_key(scope, ep_group, num_experts, top_k, hidden_size, num_max_tokens_per_rank, num_sms,
                                 qp_margin)
        self.num_sms = num_sms
        self.num_experts = num_experts
        # Recorded so the layer can tell when a later batch outgrows it.
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        # The handle the last dispatch produced. Combine and both backward
        # passes replay against it, so it has to outlive the dispatch call.
        # Overwritten by whichever layer dispatched most recently, which is
        # safe only because callers read it before dispatching again; the
        # handle each layer needs for its backward is held by its autograd
        # node, not here.
        self.last_handle = None
        # The last forward dispatch's checkpoint-replay entry, handed to the
        # combine that consumes its handle, whose autograd node then owns it.
        self.last_pending = None
        # Layers holding this buffer. Sharing is the point, so the last holder
        # to let go is the one that may free it.
        self.holders = 0
        self.destroyed = False
        # Buffer construction is collective and allocates fabric resources, so
        # it's often where an unsuitable cluster kills the process silently.
        logger.info(f"AutoEP DeepEP buffer built: capacity={num_max_tokens_per_rank} sms={num_sms} "
                    f"qps={_qps_for_sms(num_sms, qp_margin)}")

    def dispatch(self, tokens: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor):
        """Send tokens to their experts, returning rows, weights and handle.

        The weights travel with the tokens because the reduction that uses
        them happens on the receiving side, after the experts have run.
        """
        recv_x, recv_weights, handle, _ = self._expanded_dispatch(tokens, topk_idx, topk_weights)
        return recv_x, recv_weights, handle

    def _expanded_dispatch(self, tokens: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                           **stream_options):
        """The forward dispatch behind :meth:`dispatch` and :meth:`dispatch_async`; ``stream_options`` are DeepEP's
        asynchronous-call arguments."""
        topk_idx, topk_weights = self._dispatch_routing(topk_idx, topk_weights)
        recv_x, _, recv_weights, handle, event = self.buffer.dispatch(
            tokens,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=self.num_experts,
            # Group arrivals by expert rather than by source rank. The
            # grouped GEMM walks contiguous per-expert ranges, so the default
            # source-major layout has the right number of rows in an order the
            # GEMM cannot use.
            do_expand=True,
            # No per-expert padding: the counts that become the GEMM's group
            # offsets have to describe the rows that are actually there.
            expert_alignment=1,
            num_sms=self.num_sms,
            **stream_options,
        )
        # The returned event only holds anything when the call was made with
        # async_with_compute_stream; a synchronous result is already usable.
        self.last_handle = handle
        return recv_x, recv_weights, handle, event

    def _dispatch_routing(self, topk_idx: torch.Tensor, topk_weights: torch.Tensor):
        """The routing in the dtypes DeepEP's dispatch reads; each tensor already in its dtype is returned as is."""
        # DeepEP reduces in float32, and the router's scores may be bf16.
        return topk_idx.to(self.deep_ep.topk_idx_t), topk_weights.float()

    def dispatch_with_handle(self, tokens: torch.Tensor, handle) -> torch.Tensor:
        """Replay a dispatch against a cached handle.

        Used as the backward of a combine, which scatters the combined
        gradient back to the rows that contributed to it.
        """
        recv_x, _ = self._dispatch_with_handle(tokens, handle)
        return recv_x

    def _dispatch_with_handle(self, tokens: torch.Tensor, handle, **stream_options):
        """The cached dispatch behind :meth:`dispatch_with_handle` and :meth:`dispatch_with_handle_async`."""
        recv_x, _, _, _, event = self.buffer.dispatch(
            tokens,
            handle=handle,
            num_sms=self.num_sms,
            # DeepEP takes do_expand from this argument, defaulting to False, even
            # for a cached dispatch, while combine reads it from the handle. The
            # forward dispatch is expanded, so the replay must ask for it too.
            do_expand=handle.do_expand,
            **stream_options,
        )
        return recv_x, event

    def replay_dispatch(self, tokens: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, handle):
        """Repeat a forward dispatch in the layout its handle recorded.

        Used when activation checkpointing recomputes a forward dispatch. The
        routing must be the one the handle was built from; a different routing
        cannot be reproduced from it.
        """
        recv_x, recv_weights, _ = self._replayed_dispatch(tokens, topk_idx, topk_weights, handle)
        self.last_handle = handle
        return recv_x, recv_weights, handle

    def _replayed_dispatch(self, tokens: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, handle,
                           **stream_options):
        """The replay behind :meth:`replay_dispatch` and :meth:`replay_dispatch_async`."""
        recorded = handle.topk_idx
        selected = topk_idx.to(recorded.dtype)
        if selected.shape != recorded.shape:
            raise RuntimeError(f"activation checkpointing recomputed a DeepEP dispatch with routing of shape "
                               f"{tuple(selected.shape)}, but its forward pass routed {tuple(recorded.shape)}")
        # Checked on the device: comparing on the host would stall every recomputed layer.
        torch._assert_async((selected == recorded).all(), "activation checkpointing recomputed a different routing")
        recv_x, _, recv_weights, _, event = self.buffer.dispatch(
            tokens,
            topk_weights=None if topk_weights is None else topk_weights.float(),
            handle=handle,
            num_sms=self.num_sms,
            do_expand=handle.do_expand,
            **stream_options,
        )
        return recv_x, recv_weights, event

    def capture_event(self, topk_idx: torch.Tensor, topk_weights: torch.Tensor):
        """An event on the current stream, for :meth:`dispatch_async` to start after instead of after everything.

        Returns the routing in the dtypes the dispatch reads, and the event. The transfer waits only for the work
        before the event, so a cast queued after it, as the dispatch would otherwise make, could still be unwritten
        when DeepEP's stream reads it.
        """
        topk_idx, topk_weights = self._dispatch_routing(topk_idx, topk_weights)
        return topk_idx, topk_weights, self.buffer.capture()

    def dispatch_async(self,
                       tokens: torch.Tensor,
                       topk_idx: torch.Tensor,
                       topk_weights: torch.Tensor,
                       previous_event=None):
        """:meth:`dispatch` on DeepEP's stream, also returning the event to wait on before reading the result.

        The current stream does not wait for it, so work queued next runs while the transfer is in flight. The
        host still waits for the received row counts, as a fresh dispatch must. With ``previous_event`` (from
        :meth:`capture_event`, which also returns the ``topk_idx`` and ``topk_weights`` to pass here) the transfer
        waits only for the work before that event, so computation queued after it, before this call, keeps the GPU
        busy while the host waits.
        """
        return self._expanded_dispatch(
            tokens,
            topk_idx,
            topk_weights,
            previous_event=previous_event,
            # DeepEP requires this with previous_event: the outputs must not take memory the compute stream is
            # still using for the work queued after the event.
            allocate_on_comm_stream=previous_event is not None,
            async_with_compute_stream=True)

    def replay_dispatch_async(self, tokens: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, handle):
        """:meth:`replay_dispatch` on DeepEP's stream, returning the event to wait on before reading the result."""
        return self._replayed_dispatch(tokens, topk_idx, topk_weights, handle, async_with_compute_stream=True)

    def dispatch_with_handle_async(self, tokens: torch.Tensor, handle):
        """:meth:`dispatch_with_handle` on DeepEP's stream, returning the event to wait on before reading."""
        return self._dispatch_with_handle(tokens, handle, async_with_compute_stream=True)

    def combine_async(self, rows: torch.Tensor, handle):
        """:meth:`combine` on DeepEP's stream, returning the event to wait on before reading the result."""
        combined, _, event = self.buffer.combine(rows,
                                                 handle=handle,
                                                 num_sms=self.num_sms,
                                                 async_with_compute_stream=True)
        return combined, event

    def combine_with_weight_grad(self, rows: torch.Tensor, handle, weight_grads=None):
        """Combine that also reduces the routing-weight gradient.

        Used as the backward of a dispatch. Dispatch replicates a token's
        routing weight to every rank that expert-owns it, so the adjoint is a
        sum over those copies, which is exactly what combine does to the
        weights it carries.
        """
        combined, combined_weights, _ = self.buffer.combine(rows,
                                                            handle=handle,
                                                            topk_weights=weight_grads,
                                                            num_sms=self.num_sms)
        return combined, combined_weights

    def combine_with_weight_grad_async(self, rows: torch.Tensor, handle, weight_grads=None):
        """:meth:`combine_with_weight_grad` on DeepEP's stream, returning the event to wait on before reading.

        The current stream does not wait for it, so work queued next runs while the combine is in flight.
        """
        combined, combined_weights, event = self.buffer.combine(rows,
                                                                handle=handle,
                                                                topk_weights=weight_grads,
                                                                num_sms=self.num_sms,
                                                                async_with_compute_stream=True)
        return combined, combined_weights, event

    def combine(self, rows: torch.Tensor, handle) -> torch.Tensor:
        """Reduce expert outputs back to the tokens they came from.

        Deliberately does not pass ``topk_weights``. DeepEP's combine does not
        multiply the rows by those weights; it transports and reduces them
        alongside, returning them separately. Handing the routing weights here
        would therefore drop them from the result, so the layer applies them to
        the rows itself.
        """
        combined, _, _ = self.buffer.combine(rows, handle=handle, num_sms=self.num_sms)
        return combined

    def release(self) -> None:
        """Give up one holder's claim, freeing the buffer at the last one.

        Collective at the point it frees, so every rank has to release the
        same number of times. Ranks agree because they hold the same layers.
        """
        self.holders = max(self.holders - 1, 0)
        if self.holders == 0:
            self.destroy()

    def destroy(self) -> None:
        """Release the buffer. Collective, so every rank must call it."""
        if self.destroyed:
            return
        self.destroyed = True
        self.holders = 0
        # Only if this instance is still the registered one: a caller that
        # destroys a buffer directly may already have been replaced.
        if _SHARED_EXCHANGES.get(self.key) is self:
            del _SHARED_EXCHANGES[self.key]
        self.buffer.destroy()


@contextlib.contextmanager
def sm_carveout(num_sms: int):
    """Withhold ``num_sms`` SMs from the GEMMs launched inside.

    torch._grouped_mm launches persistent kernels sized to every SM, which would leave a concurrent communication
    kernel nowhere to run.
    """
    previous = torch._C._get_sm_carveout_experimental()
    torch._C._set_sm_carveout_experimental(num_sms)
    try:
        yield
    finally:
        torch._C._set_sm_carveout_experimental(previous)


def run_with_sm_carveout(num_sms: int, compute):
    """Run ``compute`` with ``num_sms`` SMs withheld from the GEMMs it launches (see :func:`sm_carveout`)."""
    with sm_carveout(num_sms):
        return compute()


def _in_backward() -> bool:
    """Whether this thread is running inside an autograd backward pass."""
    return torch._C._current_graph_task_id() != -1


class _PendingDispatch:
    """One forward dispatch's handle, owned by the autograd node of the combine that used it."""

    __slots__ = ("handle", "__weakref__")

    def __init__(self, handle):
        self.handle = handle


class DeepEPCheckpointReplay:
    """Gives a checkpoint recompute of one layer the handle of the forward it repeats.

    DeepEP's received row order depends on arrival timing. A reentrant
    checkpoint is unaffected: its recompute builds a new graph, so the nodes
    that run backward use the recomputed handle. A non-reentrant checkpoint
    keeps the forward's nodes, holding the forward's handle, and only replaces
    the activations they saved. If the recompute dispatched afresh, combine's
    backward would scatter gradient rows in the forward's order onto expert
    activations in the recompute's order. The recompute therefore repeats the
    forward's dispatch on the forward's handle.

    Dispatches inside backward can either recompute an existing graph or
    build an inner graph under a reentrant checkpoint. An existing graph's
    handle is reusable only when exactly one forward graph remains alive.
    An earlier replay does not eliminate it: retain_graph may need it again.
    Sequential micro-batch forward/backward schedules satisfy this constraint.
    More than one live graph is an error, never a guess.
    """

    def __init__(self):
        self._entries = []

    def record(self, handle) -> _PendingDispatch:
        entry = _PendingDispatch(handle)
        self._entries = [ref for ref in self._entries if ref() is not None]
        self._entries.append(weakref.ref(entry))
        return entry

    def forward_handle(self):
        """The handle a recompute must reuse, or None when no forward graph can need one."""
        live = [entry for entry in (ref() for ref in self._entries) if entry is not None]
        if len(live) > 1:
            raise RuntimeError(
                f"An activation-checkpoint recompute of an AutoEP layer using the DeepEP backend matches "
                f"{len(live)} forward passes whose autograd graphs are still alive. It must repeat its own "
                "forward's dispatch layout, so with non-reentrant checkpointing each micro-batch must run backward "
                "before the layer's next forward, and earlier graphs must not be kept for another backward. "
                "Use reentrant checkpointing (use_reentrant=True) to run several forwards before their backwards.")
        if not live:
            return None
        return live[0].handle


def _conform_rows(tensor: torch.Tensor, shape) -> torch.Tensor:
    """Trim or zero-extend ``tensor`` to ``shape``'s row count.

    DeepEP returns whole buffers sized for the worst case, but autograd checks
    a gradient against the exact input it corresponds to. Rows beyond the ones
    that carried tokens hold no gradient, so trimming discards nothing and
    extending contributes nothing.
    """
    rows = shape[0]
    if tensor.shape[0] == rows:
        return tensor
    if tensor.shape[0] > rows:
        return tensor[:rows]
    extended = tensor.new_zeros((rows, ) + tuple(tensor.shape[1:]))
    extended[:tensor.shape[0]] = tensor
    return extended


class _DeepEPDispatch(torch.autograd.Function):
    """Forward dispatch whose backward is the matching combine."""

    @staticmethod
    def forward(ctx,
                exchange: DeepEPExchange,
                tokens: torch.Tensor,
                topk_idx: torch.Tensor,
                topk_weights: torch.Tensor,
                recorded_handle=None,
                weight_grad_slot=None,
                *expert_weights):
        if recorded_handle is None:
            received, recv_weights, handle = exchange.dispatch(tokens, topk_idx, topk_weights)
        else:
            received, recv_weights, handle = exchange.replay_dispatch(tokens, topk_idx, topk_weights, recorded_handle)
        # With a slot, the experts leave their weight gradients there, and this backward returns them: the expert
        # weights are inputs here, though the dispatch does not read them.
        ctx.weight_grad_slot = weight_grad_slot
        ctx.num_expert_weights = len(expert_weights)
        ctx.exchange = exchange
        ctx.handle = handle
        ctx.tokens_shape = tokens.shape
        ctx.weights_shape = None if topk_weights is None else topk_weights.shape
        # Dispatch moves the weights alongside the tokens, so the received
        # copies are what downstream code differentiates; returning them makes
        # autograd carry their gradient back to the router gate. Without this
        # the gate silently receives nothing and stops learning.
        return received, recv_weights

    @staticmethod
    def backward(ctx, grad_received, grad_recv_weights):
        rows = grad_received.contiguous()
        row_weights = None if grad_recv_weights is None else grad_recv_weights.contiguous()
        expert_grads = (None, ) * ctx.num_expert_weights
        if ctx.weight_grad_slot is None:
            grad_tokens, grad_weights = ctx.exchange.combine_with_weight_grad(rows, ctx.handle, row_weights)
        else:
            # Send the experts' input gradient first, and compute their weight gradients while it is in flight.
            grad_tokens, grad_weights, event = ctx.exchange.combine_with_weight_grad_async(
                rows, ctx.handle, row_weights)
            try:
                expert_grads = run_with_sm_carveout(ctx.exchange.num_sms, ctx.weight_grad_slot.run)
            finally:
                event.current_stream_wait()
        conformed_weights = None
        if grad_weights is not None and ctx.weights_shape is not None:
            conformed_weights = _conform_rows(grad_weights, ctx.weights_shape).reshape(ctx.weights_shape)
        return (None, _conform_rows(grad_tokens, ctx.tokens_shape), None, conformed_weights, None, None, *expert_grads)


def _save_combine_context(ctx, exchange: DeepEPExchange, rows: torch.Tensor, handle) -> None:
    pending = getattr(exchange, "last_pending", None)
    if pending is not None and pending.handle is handle:
        # Keeps the forward's replay entry alive exactly as long as the graph that needs its layout.
        ctx.pending = pending
        exchange.last_pending = None
    ctx.exchange = exchange
    ctx.handle = handle
    # The backward dispatch hands back a whole buffer, while autograd requires the gradient to match its input.
    ctx.rows_shape = rows.shape


class _DeepEPCombine(torch.autograd.Function):
    """Combine whose backward is the matching dispatch, on the same handle."""

    @staticmethod
    def forward(ctx, exchange: DeepEPExchange, rows: torch.Tensor, handle):
        _save_combine_context(ctx, exchange, rows, handle)
        return exchange.combine(rows, handle)

    @staticmethod
    def backward(ctx, grad_combined):
        grad_rows = ctx.exchange.dispatch_with_handle(grad_combined.contiguous(), ctx.handle)
        return None, _conform_rows(grad_rows, ctx.rows_shape), None


class _RecordedDeepEPCombine(_DeepEPCombine):
    """A combine whose result nobody reads: records the same backward and skips the transfer.

    For ``skip_recompute_combine``. The output is NaN, so that a reader the layer's contract rules out fails
    loudly instead of training on garbage.
    """

    @staticmethod
    def forward(ctx, exchange: DeepEPExchange, rows: torch.Tensor, handle):
        _save_combine_context(ctx, exchange, rows, handle)
        # The handle keeps the [tokens, top_k] routing it was dispatched with.
        num_tokens = handle.topk_idx.shape[0]
        return rows.new_full((num_tokens, rows.shape[1]), float("nan"))


def deepep_dispatch(exchange: DeepEPExchange,
                    tokens: torch.Tensor,
                    topk_idx: torch.Tensor,
                    topk_weights: torch.Tensor,
                    replay: DeepEPCheckpointReplay | None = None,
                    *,
                    weight_grad_slot=None,
                    expert_weights=()):
    """Dispatch tokens and their routing weights, keeping both differentiable.

    ``weight_grad_slot`` and ``expert_weights`` overlap the backward: the experts leave the weight gradients of
    ``expert_weights`` in the slot, and this dispatch's backward computes them while it sends the experts' input
    gradient back.

    ``replay`` is the calling layer's record of its forward dispatches, which
    makes non-reentrant activation checkpointing recompute them faithfully.
    """
    inside_backward = replay is not None and _in_backward()
    recorded_handle = replay.forward_handle() if inside_backward else None
    received, recv_weights = _DeepEPDispatch.apply(exchange, tokens, topk_idx, topk_weights, recorded_handle,
                                                   weight_grad_slot, *expert_weights)
    # An outer reentrant checkpoint can build an inner graph during backward. A fresh grad-enabled dispatch
    # still needs recording there; only a dispatch actually replaying a handle can reuse its existing entry.
    if replay is not None and recorded_handle is None and torch.is_grad_enabled():
        exchange.last_pending = replay.record(exchange.last_handle)
    return received, recv_weights, exchange


def deepep_combine(exchange: DeepEPExchange, rows: torch.Tensor, handle) -> torch.Tensor:
    return _DeepEPCombine.apply(exchange, rows, handle)


def deepep_record_combine(exchange: DeepEPExchange, rows: torch.Tensor, handle) -> torch.Tensor:
    """Record :func:`deepep_combine`'s backward without running the combine; the result is all NaN."""
    return _RecordedDeepEPCombine.apply(exchange, rows, handle)
