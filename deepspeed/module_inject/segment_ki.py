# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Segment-style kernel injection (KI) prototype.

Architecture contract (see experiments/segment-ki-proto.md):

1. The sharding plane (AutoTP) is the sole owner of tensor-parallel structure.
   This module never shards, gathers, or re-partitions weights; it only
   consumes what AutoTP already produced.
2. Kernel replacement happens strictly inside comm-free segments: a segment is
   a contiguous run of submodules whose forwards execute no collectives. Any
   module whose forward carries a collective (e.g. ``*Allreduce`` layers) is a
   hard segment boundary and is left untouched.
3. Weight-layout transforms (e.g. fusing gate/up shards) happen per shard and
   are legal only because both projections are column-parallel with the same
   input: concatenating along the output dim inside one shard never crosses a
   shard boundary.
4. Module protocols (return types, HF Cache updates) stay native: this module
   swaps computation, not the surrounding HF module contracts.

This prototype implements one kernel: ``fused_glu`` (gate+up GEMM merge with
SiLU-mul), applied to structurally-detected gated MLPs. Detection is by
structure (attribute names + collective markers), not by HF class names, so
the same pattern serves every family that lays out its MLP as
gate_proj/up_proj/down_proj.
"""

import inspect
import itertools
import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Callable, Iterable, List, Optional

import torch
import torch.nn.functional as F

# AutoTP layer classes whose forward performs an output all-reduce. These are
# the canonical segment boundaries. Importing layers lazily keeps this module
# importable in builds without AutoTP materialized.
from deepspeed.accelerator import get_accelerator
from deepspeed.module_inject.layers import LinearAllreduce, SubParamLinearAllreduce

# Only list base classes here — isinstance() covers all subclasses
# automatically (e.g., Yuan_LinearAllreduce and Conv_LinearALlreduce are
# caught via LinearAllreduce). Do not add subclasses to this tuple.
_ALLREDUCE_LAYERS = (LinearAllreduce, SubParamLinearAllreduce)


class RolloutInvalidatedError(RuntimeError):
    """A rollout cannot use the current graph or derived weights."""


def _has_backend_cache(op) -> bool:
    return callable(getattr(op, "refresh_weights", None))


# Capture and replay submissions must not race an installer freeing their inputs.
# No device-wide fence is needed: only streams that submitted affected replays wait.
_GRAPH_LOCK = threading.RLock()
_GRAPH_READERS = set()
# Serialize writes without holding the graph lock over a refresh or a forward.
_REFRESH_LOCK = threading.RLock()
_TP_ROLLOUTS = {}
_UPDATES = {}
_READS = {}  # last outstanding event and affected owners, per stream
_FAILED = weakref.WeakValueDictionary()
_FAILED_OPAQUE = {}  # handles that cannot be weakly referenced, until repaired


def _serialize_graph_updates(fn):

    @wraps(fn)
    def run(*args, **kwargs):
        with _REFRESH_LOCK, _GRAPH_LOCK:
            return fn(*args, **kwargs)

    return run


class _GraphReads:
    """One capture's dependencies, independent of the lifetime of its graph object."""

    def __init__(self, root, owners, has_cache):
        self.root = id(root)
        self.owners = owners
        self.streams = set() if has_cache else None
        self.lock = threading.Lock()
        self.valid = True
        _GRAPH_READERS.add(self)

    def retire(self):
        with _GRAPH_LOCK:
            if self not in _GRAPH_READERS:
                return
            # Close the submission gate before draining the streams. Replays
            # of unrelated graphs take their own lock and can keep running.
            with self.lock:
                self.valid = False
            for stream in self.streams or ():
                stream.synchronize()
            _GRAPH_READERS.remove(self)


def _retire(owner, *, backend=False):
    retain = getattr(owner, "_retain_graph_weights", None) if backend else None
    with _GRAPH_LOCK:
        for reads in tuple(_GRAPH_READERS):
            if id(owner) not in reads.owners and not (backend and None in reads.owners):
                continue
            request = _TP_ROLLOUTS.get(reads.root)
            if request is None or not callable(retain):
                reads.retire()
            else:
                # A graph keeps the first snapshot through its last replay.
                handles = request.retained.setdefault(reads, {})
                if id(owner) not in handles:
                    handles[id(owner)] = retain()


class _SegkiGraph:

    def __init__(self, graph, root, owners, has_cache):
        self.graph = graph
        self.reads = _GraphReads(root, owners, has_cache)
        # Shutdown may drop the graph while earlier replays are still queued.
        weakref.finalize(self, self.reads.retire).atexit = False


def segki_graph_valid(graph):
    return not isinstance(graph, _SegkiGraph) or graph.reads.valid


def segki_replay(graph, accelerator):
    if not isinstance(graph, _SegkiGraph):
        return accelerator.replay_graph(graph)
    with graph.reads.lock:
        if not graph.reads.valid:
            raise RolloutInvalidatedError("segKI weights changed during graph generation. Retry the rollout.")
        if graph.reads.streams is not None:
            graph.reads.streams.add(accelerator.current_stream())
        accelerator.replay_graph(graph.graph)


class _CacheAccess:
    """Identify shared storage by the actual bindings, including unhashable backends."""

    def __init__(self, layers):
        self.owners = set()
        self.mutable = set()
        for layer in layers:
            state = vars(layer)
            callbacks = state.get("_ki_refresh_fns", ())
            if callbacks or "_ki_binding" in state:
                self.owners.add(id(layer))
            if not callbacks:
                continue
            self.mutable.add(id(layer))
            bindings = state.get("_ki_backend_attrs", {})
            if any(fn not in bindings.values() for fn in callbacks):
                self.owners.add(None)  # independent callback with unknown dependencies
            for attr in bindings:
                op = getattr(layer, attr)
                if _has_backend_cache(op):
                    self.owners.add(id(op))
                    if not callable(getattr(op, "_retain_graph_weights", None)):
                        self.mutable.add(id(op))
                        self.mutable.add(None)  # conflicts with unknown readers

    def conflicts(self, writer):
        return None in writer.owners or not self.owners.isdisjoint(writer.mutable)


class _TPRollout:
    """Share snapshots until the last reader of this graph root exits."""

    def __init__(self, layers):
        self.access = _CacheAccess(layers)
        self.readers = self.protected = 0
        self.retained = {}


def _record_event(stream):
    try:
        event = get_accelerator().Event()
        event.record()
        return event
    except RuntimeError:
        # A failed recording must neither strand a reader nor lose the
        # writer's dependency. Keep the stream itself as a fallback fence.
        from deepspeed.utils import logger
        logger.warning_once("Could not record a segKI event. Waiting on the affected stream at refresh.")
        return stream


@contextmanager
def segki_tp_rollout(module, *, layers=None, interruptible=False):
    """Register before checking availability, without holding a lock over collectives."""
    key = id(module)
    with _GRAPH_LOCK:
        request = _TP_ROLLOUTS.get(key)
        if request is None:
            request = _TP_ROLLOUTS[key] = _TPRollout(module.modules() if layers is None else layers)
        request.readers += 1
        request.protected += not interruptible
    try:
        yield
    finally:
        ready = []
        with _GRAPH_LOCK:
            stream = get_accelerator().current_stream()
            if stream is not None:
                # A returned eager forward can still have reads in flight.
                owners = request.access.owners
                if stream in _READS and not _READS[stream][1].query():
                    owners = owners | _READS[stream][0]
                _READS[stream] = owners, _record_event(stream)
            request.readers -= 1
            request.protected -= not interruptible
            if not request.readers:
                del _TP_ROLLOUTS[key]
                for reads in request.retained:
                    reads.retire()
                for update in _UPDATES.values():
                    if request in update.waiting:
                        update.waiting.remove(request)
                        if not update.waiting:
                            ready.append(update)
        for update in ready:
            try:
                update.run()
            except Exception:
                # Report the failure to the writer's next request, not to an
                # unrelated reader finishing a successful collective.
                from deepspeed.utils import logger
                logger.exception("Deferred segKI refresh failed. Retry sync_weights().")


def segki_refresh_pending(module):
    if not (_UPDATES or _FAILED or _FAILED_OPAQUE):
        return False
    with _GRAPH_LOCK:
        active = _TP_ROLLOUTS.get(id(module))
        owners = (active.access if active else _CacheAccess(module.modules())).owners
        return (not owners.isdisjoint(_FAILED) or not owners.isdisjoint(_FAILED_OPAQUE)
                or any(not owners.isdisjoint(u.reserved) for u in _UPDATES.values()))


@contextmanager
def segki_capture(module, accelerator):
    """Publish a capture under the same lock used to invalidate its dependencies."""
    with _GRAPH_LOCK:
        access = _CacheAccess(module.modules())
        # Some accelerators expose the graph API before the runtime can
        # provide a graph. Check the real allocation, not a throwaway probe.
        graph = accelerator.create_graph()
        if graph is None:
            raise ValueError("graph capture is not supported on the current accelerator")
        tracked = _SegkiGraph(graph, module, access.owners, bool(access.mutable)) if access.owners else graph
        with accelerator.capture_to_graph(graph):
            yield tracked


def _refresh_backend(op, backends) -> None:
    global _BACKEND_GENERATION
    if _has_backend_cache(op):
        _retire(op, backend=True)
        _BACKEND_GENERATION += 1
        backends[id(op)] = op
        op.refresh_weights()


def _bind_backend(module, attr, op, refreshed, refresh_fn, *, python_cache=False) -> None:
    """Associate a live handle with its refresh callback at the point of installation."""
    bindings = module.__dict__.get("_ki_backend_attrs", {})
    # A single callback may own several handles. A fallback on one must
    # not unregister the remaining stateful bindings.
    enabled = python_cache or _has_backend_cache(op) or any(
        name != attr and fn is refresh_fn and _has_backend_cache(getattr(module, name))
        for name, fn in bindings.items())
    registered = refresh_fn in module.__dict__.get("_ki_refresh_fns", ())
    if bindings.get(attr) is refresh_fn and getattr(module, attr) is op and registered == enabled:
        return
    if hasattr(module, attr):
        _retire(module)
        # A peer sharing the weights can refill either cache while detached.
        for handle in (getattr(module, attr), op):
            if _has_backend_cache(handle) and id(handle) not in refreshed:
                with _refill_cache({id(module), id(handle)}) as backends:
                    _refresh_backend(handle, backends)
                refreshed[id(handle)] = handle
    setattr(module, attr, op)
    module._ki_backend_attrs = {**bindings, attr: refresh_fn}
    _register_refresh(module, refresh_fn, enabled=enabled)
    # The captured forward can change even when neither backend caches weights.
    module._ki_binding = object()


def _register_refresh(module: torch.nn.Module,
                      fn: Callable[[torch.nn.Module], Optional[Iterable[object]]],
                      *,
                      enabled: bool = True) -> None:
    """Register an unbound cache refresh that may also return the module's live backend handles."""
    callbacks = module.__dict__.get("_ki_refresh_fns", ())
    if enabled:
        if fn not in callbacks:
            module._ki_refresh_fns = (*callbacks, fn)
    elif fn in callbacks:
        # A reinstall can switch to a stateless backend. Keep other installers' callbacks.
        remaining = tuple(callback for callback in callbacks if callback != fn)
        if remaining:
            module._ki_refresh_fns = remaining
        else:
            del module._ki_refresh_fns


def carries_collective(module: torch.nn.Module) -> bool:
    """True if the module's own forward executes a collective."""
    return isinstance(module, _ALLREDUCE_LAYERS)


def _tp_rank_and_size(module: torch.nn.Module):
    """This rank's index and the size of the tensor-parallel group of ``module``'s collective.

    Only the ranks that all-reduce a layer's output hold the same activations,
    so the world, which also spans data-parallel replicas, cannot stand in for it.
    A module without a collective is not sharded.
    """
    if not carries_collective(module) or module.mp_group is None:
        return 0, 1
    import deepspeed.comm as dist
    return dist.get_rank(group=module.mp_group), dist.get_world_size(group=module.mp_group)


@dataclass
class GLUSegment:
    """A gated-MLP segment: gate/up are comm-free projections, down is the
    collective-bearing boundary that must be delegated to untouched."""
    parent: torch.nn.Module
    gate: torch.nn.Module
    up: torch.nn.Module
    down: torch.nn.Module


def _find_fusable_projections(root: torch.nn.Module, attr_names: tuple) -> dict:
    """Yield (module, projections_dict) for each module under ``root`` whose
    named projections are bias-free, comm-free linear-like layers with a
    2-D weight.

    Duck-typed (weight + bias attrs): AutoTP replaces nn.Linear with a
    LinearLayer wrapper that still exposes both. Shard-aware fusion is
    unnecessary — the kernels derive per-rank shapes from weight.shape,
    so sharded weights work unchanged at any TP degree.
    """
    for module in root.modules():
        projections = {name: getattr(module, name, None) for name in attr_names}
        if not all(p is not None and hasattr(p, "weight") and hasattr(p, "bias") for p in projections.values()):
            continue
        if any(p.weight is None or p.weight.dim() != 2 for p in projections.values()):
            continue
        if any(p.bias is not None for p in projections.values()):
            continue
        if any(carries_collective(p) for p in projections.values()):
            continue
        yield module, projections


def _is_silu_activation(act) -> bool:
    """True when ``act`` is SiLU as a torch module, the plain function, or
    transformers' SiLUActivation wrapper (what Qwen3.5 MLPs carry)."""
    if isinstance(act, torch.nn.SiLU):
        return True
    if act is torch.nn.functional.silu:
        return True
    return type(act).__name__ == "SiLUActivation"


def find_glu_segments(root: torch.nn.Module) -> List[GLUSegment]:
    """Detect gated MLPs by structure (gate_proj/up_proj/down_proj attribute set)."""
    segments = []
    # Only gate/up are fused (read directly by the kernel); down_proj is
    # delegated to its own forward, so it may carry a collective — under
    # AutoTP it is a LinearAllreduce and must stay excluded from the
    # comm-free check above.
    for module, p in _find_fusable_projections(root, ("gate_proj", "up_proj")):
        down = getattr(module, "down_proj", None)
        if down is None or not hasattr(down, "weight"):
            continue
        # The fused replacement hardcodes SiLU, while the name-based selector
        # also matches GELU-gated families (e.g. Gemma). Only fuse when the
        # module's own activation is positively identified as SiLU.
        activations = [getattr(module, name, None) for name in ("act_fn", "activation_fn", "activation_func")]
        if not any(_is_silu_activation(act) for act in activations if act is not None):
            continue
        segments.append(GLUSegment(parent=module, gate=p["gate_proj"], up=p["up_proj"], down=down))
    return segments


def _native_kernel_ready(kernel_op, hidden, *weights) -> bool:
    """The CUDA kernels read raw BFloat16 pointers only, so anything else
    (fp16 weights, non-contiguous views) must take the composite reference
    path instead of raising inside the binding."""
    if kernel_op is None:
        return False
    # Contiguity does not imply that a raw pointer sees the logical values.
    if not hidden.is_contiguous() or hidden.dtype is not torch.bfloat16 or hidden.is_neg():
        return False
    from deepspeed.accelerator import get_accelerator
    if not get_accelerator().on_accelerator(hidden):
        return False
    return all(w.is_contiguous() and w.dtype is torch.bfloat16 and not w.is_neg() for w in weights)


class DualWeightGluGEMV(torch.autograd.Function):
    """silu(hidden @ gate_w.T) * (hidden @ up_w.T) reading weights directly.

    Forward (b=1): fused kernel (one warp per output feature, coalesced
    reads from both weight matrices, fp32 accumulation).
    Forward (b>1): two GEMMs + elementwise activation.
    Backward: standard PyTorch ops — gradients flow to the
    original gate.weight / up.weight Parameters.
    """

    @staticmethod
    def forward(ctx, hidden, gate_w, up_w, kernel_op):
        ctx.save_for_backward(hidden, gate_w, up_w)
        if _native_kernel_ready(kernel_op, hidden, gate_w, up_w):
            if hidden.dim() == 1:
                # grouped_linear's flat path dispatches M=1 to the GEMV
                # kernels internally
                return kernel_op.grouped_linear(hidden, [gate_w, up_w], True)[0]
            if hidden.dim() == 2:
                # Route through grouped_linear: the backend dispatcher owns
                # the WMMA-vs-composite crossover (arch-adaptive since loop 2)
                return kernel_op.grouped_linear(hidden, [gate_w, up_w], True)[0]
        from deepspeed.module_inject.kernel_reference import grouped_linear
        return grouped_linear(hidden, [gate_w, up_w], True)[0]

    @staticmethod
    def backward(ctx, grad_out):
        hidden, gate_w, up_w = ctx.saved_tensors
        gate_out = torch.matmul(hidden, gate_w.t())
        up_out = torch.matmul(hidden, up_w.t())
        sig = torch.sigmoid(gate_out)
        silu_prime = sig * (1.0 + gate_out * (1.0 - sig))
        grad_gate_coef = silu_prime * up_out * grad_out
        grad_up_coef = (gate_out * sig) * grad_out
        if hidden.dim() == 1:
            grad_gate_w = torch.outer(grad_gate_coef, hidden).view_as(gate_w)
            grad_up_w = torch.outer(grad_up_coef, hidden).view_as(up_w)
            grad_hidden = torch.matmul(grad_gate_coef, gate_w) + torch.matmul(grad_up_coef, up_w)
        else:
            # Training activations are [batch, seq, hidden]; .t() only works
            # on 2-D, so flatten the leading dims as the GDN backward does.
            flat_hidden = hidden.reshape(-1, hidden.shape[-1])
            grad_gate_w = torch.matmul(grad_gate_coef.reshape(-1, grad_gate_coef.shape[-1]).t(),
                                       flat_hidden).view_as(gate_w)
            grad_up_w = torch.matmul(grad_up_coef.reshape(-1, grad_up_coef.shape[-1]).t(), flat_hidden).view_as(up_w)
            grad_hidden = torch.matmul(grad_gate_coef, gate_w) + torch.matmul(grad_up_coef, up_w)
        return grad_hidden, grad_gate_w, grad_up_w, None


class GDNInputProj(torch.autograd.Function):
    """GDN input projections (qkv|z|b|a) reading the four original weights.

    Forward (b=1): flat GEMV path (dispatched by grouped_linear); b>1
    four weight matrices, no concatenation.
    Forward (b>1): four GEMMs concatenated on the fly.
    Backward: standard PyTorch ops — gradients flow to the original
    in_proj_qkv/z/b/a Parameters.
    """

    @staticmethod
    def forward(ctx, hidden, w_qkv, w_z, w_b, w_a, kernel_op):
        ctx.save_for_backward(hidden, w_qkv, w_z, w_b, w_a)
        if _native_kernel_ready(kernel_op, hidden, w_qkv, w_z, w_b, w_a):
            if hidden.dim() == 1:
                return kernel_op.grouped_linear(hidden, [w_qkv, w_z, w_b, w_a], False)[0]
            if hidden.dim() == 3 and hidden.shape[1] == 1:
                # decode activations arrive [B,1,H]; flatten for the grouped kernel
                x2 = hidden.reshape(hidden.shape[0], -1)
                out = kernel_op.grouped_linear(x2, [w_qkv, w_z, w_b, w_a], False)[0]
                return out.view(hidden.shape[0], 1, -1)
            if hidden.dim() == 2:
                return kernel_op.grouped_linear(hidden, [w_qkv, w_z, w_b, w_a], False)[0]
        from deepspeed.module_inject.kernel_reference import grouped_linear
        parts = grouped_linear(hidden, [w_qkv, w_z, w_b, w_a], False)
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    @classmethod
    def apply6(cls, x, q_w, k_w, v_w, z_w, b_w, a_w, kernel_op):
        """TP block-sliced GDN in_proj through the same grouped_linear
        interface as the fused 4-mat form (path consistency TP=1/TP=2).
        Callers that pre-concatenated pass the same tensor for q/k/v and
        for z/b/a: identical weights collapse to a 2-mat group."""
        if q_w is k_w and k_w is v_w and z_w is b_w and b_w is a_w:
            ws = [q_w, z_w]
        else:
            ws = [q_w, k_w, v_w, z_w, b_w, a_w]
        if _native_kernel_ready(kernel_op, x, *ws):
            if hasattr(kernel_op, "grouped_linear"):
                out = kernel_op.grouped_linear(x, ws, False)
                if len(out) == 2:
                    return torch.cat(out, -1)
                return out[0]
        return torch.cat([torch.nn.functional.linear(x, w) for w in ws], dim=-1)

    @staticmethod
    def backward(ctx, grad_out):
        hidden, w_qkv, w_z, w_b, w_a = ctx.saved_tensors
        rows = (w_qkv.shape[0], w_z.shape[0], w_b.shape[0], w_a.shape[0])
        # Slice grad_out back per weight, then standard GEMM backward.
        g0 = grad_out[..., :rows[0]]
        g1 = grad_out[..., rows[0]:rows[0] + rows[1]]
        g2 = grad_out[..., rows[0] + rows[1]:rows[0] + rows[1] + rows[2]]
        g3 = grad_out[..., rows[0] + rows[1] + rows[2]:]
        if hidden.dim() == 1:
            grads_w = tuple(
                torch.outer(g, hidden).view_as(w) for g, w in ((g0, w_qkv), (g1, w_z), (g2, w_b), (g3, w_a)))
            grad_hidden = (torch.matmul(g0, w_qkv) + torch.matmul(g1, w_z) + torch.matmul(g2, w_b) +
                           torch.matmul(g3, w_a))
        else:
            flat = hidden.reshape(-1, hidden.shape[-1])
            grads_w = tuple(
                torch.matmul(g.reshape(-1, g.shape[-1]).t(), flat).view_as(w)
                for g, w in ((g0, w_qkv), (g1, w_z), (g2, w_b), (g3, w_a)))
            grad_hidden = (torch.matmul(g0, w_qkv) + torch.matmul(g1, w_z) + torch.matmul(g2, w_b) +
                           torch.matmul(g3, w_a))
        return (grad_hidden, ) + grads_w + (None, )


def _dual_weight_glu_forward(self, input):
    """Replacement forward: reads gate_proj.weight and up_proj.weight
    directly (zero copies).  b=1 uses the fused dual-weight GEMV kernel;
    b>1 falls through to the original projections.  Gradients flow to the
    original Parameters through autograd.Function — train and generate share
    the same path with no forward switching."""
    # One hidden vector in any [*, 1, hidden] / [1, hidden] / [hidden]
    # shape — HF decode activations arrive as [1, 1, hidden], so keying on
    # dim()==2 would exclude the exact greedy-decode case this fusion
    # targets. The kernel op handles a flat vector; reshape on the way out.
    m = input.numel() // input.shape[-1]
    if input.numel() == input.shape[-1] and getattr(self, "_ki_dual_op", None) is not None:
        out = DualWeightGluGEMV.apply(input.reshape(-1), self.gate_proj.weight, self.up_proj.weight, self._ki_dual_op)
        return self.down_proj(out.reshape(*input.shape[:-1], -1))
    if 1 < m <= 32 and getattr(self, "_ki_dual_op", None) is not None:
        out = DualWeightGluGEMV.apply(input.reshape(m, -1), self.gate_proj.weight, self.up_proj.weight,
                                      self._ki_dual_op)
        return self.down_proj(out.reshape(*input.shape[:-1], -1))
    # other batches or no kernel: the composite reference (gradients also
    # correct there); measured faster than the batched GEMV kernels
    from deepspeed.module_inject.kernel_reference import grouped_linear
    glu = grouped_linear(input, [self.gate_proj.weight, self.up_proj.weight], True)[0]
    return self.down_proj(glu)


@dataclass
class GDNSegment:
    """A GatedDeltaNet middle segment for hybrid families (e.g. Qwen3.5).

    The four input projections share one input and are comm-free under TP, so
    they collapse into a single GEMM. Everything from conv1d through the FLA
    scan kernel to out_proj is delegated untouched: the ecosystem kernels are
    already state of the art and the trailing out_proj is the collective
    boundary."""
    parent: torch.nn.Module
    in_proj_qkv: torch.nn.Module
    in_proj_z: torch.nn.Module
    in_proj_b: torch.nn.Module
    in_proj_a: torch.nn.Module


def find_gdn_segments(root: torch.nn.Module) -> List[GDNSegment]:
    """Detect GatedDeltaNet blocks by structure (in_proj attribute set)."""
    segments = []
    names = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
    for module, p in _find_fusable_projections(root, names):
        segments.append(GDNSegment(parent=module, **{n: p[n] for n in names}))
    return segments


def _fused_gdn_forward(self, hidden_states, *args, **kwargs):
    """GDN block forward with the four input projections fused into one GEMM.

    Mirrors the native flow (transformers Qwen3_5GatedDeltaNet.forward) while
    delegating conv1d, the delta-rule scan, the gated norm, and the
    collective-bearing out_proj to the untouched original submodules."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_mask_to_padding_states

    # Consume the layer-level kwargs so they cannot leak into the scan call
    # (the native forward's named parameters absorb them; ours must too).
    attention_mask = kwargs.pop("attention_mask", None)
    # Transformers >= 5.24 passes `cache=` instead of `cache_params=`; consume
    # both so neither leaks into downstream calls and precomputed states work
    # across Transformers versions.
    cache_params = kwargs.pop("cache_params", None)
    cache_kw = kwargs.pop("cache", None)
    if cache_params is None:
        cache_params = cache_kw if cache_kw is not None else (args[0] if args else None)
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)

    batch_size, seq_len, _ = hidden_states.shape
    use_precomputed_states = cache_params is not None and cache_params.has_previous_state(self.layer_idx)
    # Shard-aware dims: under TP the in_proj weights are head-sharded, so all
    # split boundaries and head counts derive from the per-rank shapes (the
    # config values are the global ones). The colwise/rowwise GDN partition
    # keeps the whole block rank-local (per-head math); out_proj's AllReduce
    # is the layer's only collective.
    r, tp_size = _tp_rank_and_size(self.out_proj)
    key_dim = self.key_dim // tp_size
    value_dim = self.value_dim // tp_size
    num_v_heads = self.num_v_heads // tp_size
    num_k_heads = self.num_k_heads // tp_size

    # Fused [qkv | z | b | a] projection reading the original weights (b=1
    # flat GEMV path, b>1 on-the-fly concat) — no weight copies.
    gdn_kernel_op = getattr(self, "_ki_gdn_op", None)
    if tp_size > 1:
        # The fused [q|k|v] weight cannot be column-sharded head-aligned
        # (a contiguous row split lands mid-block), so it stays replicated
        # and each rank slices its own head ranges per block — zero-copy
        # views, no gather. z/b/a are single-block weights and shard
        # head-aligned under AutoTP.
        nq = self.key_dim // tp_size
        nv = value_dim
        qkv_w = self.in_proj_qkv.weight
        q_w = qkv_w[r * nq:(r + 1) * nq]
        k_w = qkv_w[self.key_dim + r * nq:self.key_dim + (r + 1) * nq]
        v_w = qkv_w[2 * self.key_dim + r * nv:2 * self.key_dim + (r + 1) * nv]
        x2 = hidden_states.reshape(-1, hidden_states.shape[-1])
        # Cache the per-rank concatenated weights (static during rollout):
        # one wide GEMM per group lets the backend's cuBLAS tile better
        # than six skinny row-slice GEMMs. Still routed through
        # grouped_linear — the backend owns the kernel choice.
        cw = getattr(self, "_ki_tp_cat_w", None)
        if cw is None or cw[0] is not self.in_proj_qkv.weight:
            # z/b/a stay replicated as well; slice this rank's head range out
            # of the full [v-head | per-head scalar | per-head scalar] blocks
            # so the fused layout matches the local endpoint arithmetic.
            vz = value_dim
            z_w = self.in_proj_z.weight[r * vz:(r + 1) * vz]
            b_w = self.in_proj_b.weight[r * num_v_heads:(r + 1) * num_v_heads]
            a_w = self.in_proj_a.weight[r * num_v_heads:(r + 1) * num_v_heads]
            zba_w = torch.cat([z_w, b_w, a_w])
            cw = (self.in_proj_qkv.weight, torch.cat([q_w, k_w, v_w]), zba_w)
            self._ki_tp_cat_w = cw
        fused = GDNInputProj.apply6(x2, cw[1], cw[1], cw[1], cw[2], cw[2], cw[2],
                                    gdn_kernel_op).view(batch_size, seq_len, -1)
    elif batch_size == 1 and seq_len == 1:
        fused = GDNInputProj.apply(
            hidden_states.squeeze(0).squeeze(0), self.in_proj_qkv.weight, self.in_proj_z.weight, self.in_proj_b.weight,
            self.in_proj_a.weight, gdn_kernel_op).view(1, 1, -1)
    else:
        fused = GDNInputProj.apply(hidden_states, self.in_proj_qkv.weight, self.in_proj_z.weight,
                                   self.in_proj_b.weight, self.in_proj_a.weight, gdn_kernel_op)
    qkv_end = key_dim * 2 + value_dim
    z_end = qkv_end + value_dim
    b_end = z_end + num_v_heads
    # One explicit repack of the qkv slice into the [b, conv_dim, s] layout
    # conv1d consumes; handing FLA a non-contiguous view triggers a slower
    # multi-op internal path (measured as ~40 extra launches per layer).
    # varlen keeps the transposed view: the conv package only accepts
    # seq_idx with the native memory format.
    qkv_view = fused[..., :qkv_end].transpose(1, 2)
    mixed_qkv = qkv_view if kwargs.get("seq_idx") is not None else qkv_view.contiguous()
    z = fused[..., qkv_end:z_end].reshape(batch_size, seq_len, -1, self.head_v_dim)
    b = fused[..., z_end:b_end]
    a = fused[..., b_end:]

    if use_precomputed_states and seq_len == 1 and not cache_params.layers[self.layer_idx].record_past:
        conv_state = cache_params.layers[self.layer_idx].conv_states[0]
        mixed_qkv = self._ki_gdn_conv_update(mixed_qkv, conv_state)
    else:
        if cache_params is not None:
            mixed_qkv = cache_params.update_conv_state(mixed_qkv,
                                                       self.layer_idx,
                                                       conv_kernel_size=self.conv_kernel_size)
        mixed_qkv = self._ki_gdn_conv_fn(mixed_qkv, **kwargs)
        if cache_params is not None:
            mixed_qkv = mixed_qkv[:, :, -seq_len:]

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

    gdn_op = getattr(self, "_ki_gdn_op", None)
    from deepspeed.accelerator import get_accelerator
    # The native gdn_gates op has no autograd registration, so a training
    # step through this branch would silently cut gradients to the a/b
    # projections, A_log, and dt_bias. The kernel's win is decode launch
    # overhead (a no-grad path); training runs the composite ops instead.
    # It also reads raw BFloat16 pointers only — fp16 models must take the
    # composite path rather than raise inside the binding.
    if (gdn_op is not None and get_accelerator().on_accelerator(a) and not torch.is_grad_enabled()
            and a.dtype is torch.bfloat16):
        # A_log/dt_bias are static across the rollout — cache the fp32
        # rank slice once instead of re-casting every decode step
        hv = self.num_v_heads
        cached = getattr(self, "_ki_gates_cache", None)
        if cached is None or cached[0] is not self.A_log:
            sl = (lambda t: t.detach().reshape(-1)[r * num_v_heads:(r + 1) * num_v_heads]) if hv > num_v_heads \
                else (lambda t: t.detach())
            cached = (self.A_log, sl(self.A_log).float().contiguous(), sl(self.dt_bias).float().contiguous())
            self._ki_gates_cache = cached
        a_log_f, dt_f = cached[1], cached[2]
        # gdn_gates accepts row-strided a/b, so the fused-output slices go in
        # without contiguous copies. Routed through the torch.library op so
        # inductor fuses the glue around it (route A).
        beta, g = gdn_op.gdn_gates(a, b, a_log_f, dt_f)
    else:
        beta = b.sigmoid()
        hv = self.num_v_heads
        a_log_l = self.A_log.reshape(-1)[r * num_v_heads:(r + 1) * num_v_heads] if hv > num_v_heads else self.A_log
        dt_l = self.dt_bias.reshape(-1)[r * num_v_heads:(r + 1) * num_v_heads] if hv > num_v_heads else self.dt_bias
        g = -a_log_l.float().exp() * F.softplus(a.float() + dt_l)
    if num_v_heads // num_k_heads > 1:
        rep_op = getattr(self, "_ki_gdn_op", None)
        if (rep_op is not None and hasattr(rep_op, "repeat_qk") and not torch.is_grad_enabled()
                and query.dtype is torch.bfloat16 and query.is_contiguous() and key.is_contiguous()):
            query, key = rep_op.repeat_qk(query, key, num_v_heads // num_k_heads)
        else:
            query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
            key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    recurrent_state = cache_params.layers[self.layer_idx].recurrent_states[0] if use_precomputed_states else None
    # Whitelist the scan inputs: transformers threads unrelated layer kwargs
    # (use_cache, cache_position, ...) down to every block and the fused
    # kernel signatures reject unknown names.
    scan_kwargs = dict(g=g,
                       beta=beta,
                       initial_state=recurrent_state,
                       output_final_state=cache_params is not None,
                       use_qk_l2norm_in_kernel=True)
    # The dict.get default avoids truth-value evaluation: `or` on a
    # multi-element cu-seqlens tensor raises "ambiguous boolean value".
    cu_seqlens = kwargs.get("cu_seq_lens_q", kwargs.get("cu_seqlens"))
    if cu_seqlens is not None:
        scan_kwargs["cu_seqlens"] = cu_seqlens
    core_attn_out, last_recurrent_state = self._ki_gdn_scan(query, key, value, **scan_kwargs)
    if cache_params is not None and last_recurrent_state is not None:
        cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)

    core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
    z = z.reshape(-1, self.head_v_dim)
    gdn2_op = getattr(self, "_ki_gdn_op", None)
    if (gdn2_op is not None and hasattr(gdn2_op, "gated_norm") and not torch.is_grad_enabled()
            and core_attn_out.is_contiguous() and z.is_contiguous() and core_attn_out.dtype is torch.bfloat16):
        normed = torch.empty_like(core_attn_out)
        norm_eps = getattr(self.norm, "variance_epsilon", None) or self.norm.eps
        gdn2_op.gated_norm(core_attn_out, z, self.norm.weight, normed, norm_eps)
        core_attn_out = normed
    else:
        core_attn_out = self.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
    return self.out_proj(core_attn_out)


def _bypass_parity_ok(query, key, value, kw):
    """One-shot behavioral gate for the in-place recurrent launch.

    Runs the wrapper and the direct launch on clones of the live decode
    tensors and compares outputs and final states. Any FLA build whose
    kernel contract differs (packing, grid layout) fails here once per
    process and per shape, and the scan keeps using the wrapper. The probe
    writes only to clones, never to the cache slot."""
    import logging
    try:
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        h0 = kw.get("initial_state")
        if h0 is None:
            return False
        common = dict(g=kw.get("g"),
                      beta=kw.get("beta"),
                      use_qk_l2norm_in_kernel=kw.get("use_qk_l2norm_in_kernel", False))
        with torch.no_grad():
            o_ref, ht_ref = fused_recurrent_gated_delta_rule(query,
                                                             key,
                                                             value,
                                                             initial_state=h0.clone(),
                                                             output_final_state=True,
                                                             **common)
            slot = h0.clone()
            o_b, _ = _fla_recurrent_inplace(query, key, value, initial_state=slot, **common)
        ok = (torch.allclose(o_b.float(), o_ref.float(), atol=1e-2, rtol=1e-2)
              and torch.allclose(slot.float(), ht_ref.float(), atol=1e-2, rtol=1e-2))
        if not ok:
            logging.getLogger(__name__).warning(
                "segKI FLA recurrent bypass disabled: parity probe failed on this FLA build; using the wrapper")
        return ok
    except Exception:
        return False


def _fla_recurrent_inplace(query, key, value, **kw):
    """FLA's fused recurrent with the final state written in place.

    Mirrors fla.ops.gated_delta_rule.fused_recurrent's forward wrapper —
    same grid, metaparams, and kernel — except ht is the caller's cache
    slot (== h0) instead of a fresh allocation. Assumes the decode shape
    (T==1, no cu_seqlens, gating precomputed) of the scan call site.
    """
    import triton
    from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd_kernel

    # input_guard equivalent: the kernel indexes packed layouts only, and the
    # decode q/k/v arrive as strided views of the fused projection (batch
    # stride = full fused width). Pack without copying already-dense inputs.
    q = query if query.is_contiguous() else query.contiguous()
    k = key if key.is_contiguous() else key.contiguous()
    v = value if value.is_contiguous() else value.contiguous()
    g = kw.get("g")
    beta = kw.get("beta")
    if g is not None and not g.is_contiguous():
        g = g.contiguous()
    if beta is not None and not beta.is_contiguous():
        beta = beta.contiguous()
    slot = kw["initial_state"]
    B, T, H, K = k.shape
    V = v.shape[-1]
    HV = v.shape[2]
    o = torch.empty_like(v)
    BK = triton.next_power_of_2(K)
    # the outer (bypassed) wrapper computes this default; the Triton
    # kernel cannot branch on a None host value
    scale = kw.get("scale")
    if scale is None:
        scale = K**-0.5
    BV = min(8, triton.next_power_of_2(V))
    NV = triton.cdiv(V, BV)
    fused_recurrent_gated_delta_rule_fwd_kernel[(NV * B * HV, )](
        q=q,
        k=k,
        v=v,
        g=g,
        gk=None,
        gv=None,
        beta=beta,
        A_log=None,
        dt_bias=None,
        o=o,
        h0=slot,
        ht=slot,  # in-place: each program reads its tile before writing it
        cu_seqlens=None,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        IS_BETA_HEADWISE=beta.ndim != v.ndim,
        USE_QK_L2NORM_IN_KERNEL=kw.get("use_qk_l2norm_in_kernel", False),
        APPLY_BETA_SIGMOID=False,
        ALLOW_NEG_EIGVAL=kw.get("allow_neg_eigval", False),
        STATE_V_FIRST=False,
        num_warps=1,
        num_stages=3,
    )
    return o, None  # None: the state is already in the cache slot


def _refresh_gdn(module: torch.nn.Module):
    for name in ("_ki_tp_cat_w", "_ki_conv_w_local", "_ki_gates_cache"):
        module.__dict__.pop(name, None)
    return (getattr(module, "_ki_gdn_op", None), )


def _install_gdn_segment(seg: GDNSegment, kernel_op, retired) -> bool:
    """Wire the fused forward onto a GDN block, binding its original helpers.

    The conv/scan callables are captured from the transformers module so the
    replacement keeps using the exact kernels (FLA/causal-conv1d paths and
    their cache contracts) that the native forward would have selected."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as m5

    conv_update = getattr(m5, "causal_conv1d_update", None)
    conv_fn = getattr(m5, "causal_conv1d_fn", None)
    if conv_update is None or conv_fn is None:
        return False

    parent = seg.parent

    def _local_conv_wb():
        # The conv weight channels follow the fused [q|k|v] block order; a
        # rank's local channels are one range per block, so the local weight
        # is the cat of the three rank-indexed block rows (cached — tiny).
        rk, tp_sz = _tp_rank_and_size(parent.out_proj)
        if tp_sz == 1:
            return parent.conv1d.weight.squeeze(1), parent.conv1d.bias
        nq = parent.key_dim // tp_sz
        nv = parent.value_dim // tp_sz
        w = parent.conv1d.weight.squeeze(1)
        cached = getattr(parent, "_ki_conv_w_local", None)
        if cached is not None and cached[2] == (rk, tp_sz):
            return cached[0], cached[1]
        key_dim = parent.key_dim
        wl = torch.cat([
            w[rk * nq:(rk + 1) * nq], w[key_dim + rk * nq:key_dim + (rk + 1) * nq],
            w[2 * key_dim + rk * nv:2 * key_dim + (rk + 1) * nv]
        ])
        bl = None
        if parent.conv1d.bias is not None:
            b = parent.conv1d.bias
            bl = torch.cat([
                b[rk * nq:(rk + 1) * nq], b[key_dim + rk * nq:key_dim + (rk + 1) * nq],
                b[2 * key_dim + rk * nv:2 * key_dim + (rk + 1) * nv]
            ])
        parent._ki_conv_w_local = (wl.contiguous(), bl, (rk, tp_sz))
        return wl.contiguous(), bl

    def conv_update_with_weights(mixed_qkv, conv_state):
        w, bias = _local_conv_wb()
        return conv_update(mixed_qkv, conv_state, w, bias, parent.activation)

    def conv_fn_with_weights(mixed_qkv, **kw):
        # seq_idx carries the packed-sequence boundaries; the conv takes
        # nothing else from the layer kwargs (matching the native call).
        w, bias = _local_conv_wb()
        return conv_fn(mixed_qkv, w, bias, activation=parent.activation, seq_idx=kw.get("seq_idx"))

    def scan(query, key, value, **kw):
        init_state = kw.get("initial_state")
        # decode (single token) with a live state: the in-place recurrent
        # kernel updates the cache buffer directly — no FLA output tensor,
        # no HF copy-back, half the state traffic
        step_op = getattr(parent, "_ki_gdn_op", None)
        # TP block-sliced q/k/v arrive as strided views; the in-place
        # kernel loses to FLA at TP head counts even after the occupancy
        # retune (smem staging removed: 998/2650/4161 vs 1001/2856/4238)
        # — keep the strided-view rejection so TP decodes route to FLA;
        # the re-tuned kernel still serves the TP=1 path where it wins
        if (init_state is not None and query.shape[1] == 1 and step_op is not None
                and hasattr(step_op, "gdn_recurrent_step") and not torch.is_grad_enabled()
                and query.shape[0] >= 16  # below that our block count starves vs FLA's tiling
                and query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
                and init_state.is_contiguous() and init_state.dtype is torch.float32):
            b_sz, _, h, dk = query.shape
            dv = value.shape[-1]
            out = torch.empty(b_sz, 1, h, dv, dtype=query.dtype, device=query.device)
            step_op.gdn_recurrent_step(query.squeeze(1), key.squeeze(1), value.squeeze(1), kw["g"], kw["beta"],
                                       init_state, out.squeeze(1))
            return out, None
        # Route through the block's own instance-bound kernels: transformers
        # binds the FLA fused implementations onto the module when available
        # (recurrent_gated_delta_rule/chunk_gated_delta_rule) and only falls
        # back to the pure-torch references otherwise. Newer transformers
        # (5.19+) no longer bind them per-layer; fall back to the module-level
        # torch_* implementations there.
        single = kw.get("initial_state") is not None and query.shape[1] == 1
        import os as _os
        # The raw-kernel launch must not trust its own view of FLA's kernel
        # contract: the wrapper packs strided inputs (the decode q/k/v are
        # views of the fused projection with a wider batch stride) and FLA
        # releases have changed the kernel's grid layout (0.5.2 reads a 2-D
        # grid, 0.6.0 a flattened 1-D). _fla_recurrent_inplace therefore
        # packs its inputs itself, and a one-time parity probe against the
        # wrapper gates the bypass per shape: the direct launch must
        # reproduce the wrapper on live tensors before it may replace it,
        # which silently rejects incompatible FLA builds. FLA_BYPASS=0
        # forces the wrapper path.
        _bypass = _os.environ.get("FLA_BYPASS", "1") == "1"
        if single and not torch.is_grad_enabled() and _bypass:
            shape_key = (query.shape[-2], value.shape[-2], query.shape[-1], value.shape[-1])
            verdicts = getattr(parent, "_ki_bypass_verdicts", None)
            if verdicts is None:
                verdicts = parent._ki_bypass_verdicts = {}
            if shape_key not in verdicts:
                verdicts[shape_key] = _bypass_parity_ok(query, key, value, kw)
            if verdicts[shape_key]:
                # The verified in-place launch writes the cache slot directly
                # (h0 == ht: each program reads its state tile before writing
                # it), dropping the wrapper's fresh-allocation + copy-back
                # round trip (~35us/layer/step).
                try:
                    out = _fla_recurrent_inplace(query, key, value, **kw)
                    return out
                except (ImportError, AttributeError):
                    pass  # FLA layout changed — fall through to the wrapper
        try:
            # The per-layer FLA bindings are gone on transformers 5.19+, so a
            # missing attribute is normal there; the real degradation signal is
            # fla-core itself being absent -- every GDN scan (decode and prefill)
            # then runs the eager torch decomposition, correct but ~1.6x slower
            # end-to-end (measured on Qwen3.5-4B, b=32 decode), silently.
            from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule  # noqa: F401
        except ImportError:
            from deepspeed.utils import logger as _ds_logger
            _ds_logger.warning_once("fla-core is not installed: GDN scans run the eager torch "
                                    "decompositions (~1.6x slower end-to-end); pip install fla-core")
        fn_name = "recurrent_gated_delta_rule" if single else "chunk_gated_delta_rule"
        fn = getattr(parent, fn_name, None)
        if fn is None:
            import sys
            fn = getattr(sys.modules[type(parent).__module__], f"torch_{fn_name}", None)
        if fn is None:
            raise AttributeError(f"GDN scan unavailable: neither {fn_name} nor torch_{fn_name}")
        return fn(query, key, value, **kw)

    # The TP branch slices per-rank head ranges out of the FULL [q|k|v]
    # blocks, which requires all four GDN input projections to have stayed
    # replicated. AutoTP's generic column split lands mid-block (no rank
    # holds a valid local layout); refuse loudly instead of computing on a
    # garbage layout.
    _, tp_size = _tp_rank_and_size(parent.out_proj)
    if tp_size > 1:
        expected = {
            "in_proj_qkv": 2 * parent.key_dim + parent.value_dim,
            "in_proj_z": parent.value_dim,
            "in_proj_b": parent.num_v_heads,
            "in_proj_a": parent.num_v_heads,
        }
        expected["conv1d"] = 2 * parent.key_dim + parent.value_dim
        bad = [n for n, rows in expected.items() if getattr(parent, n).weight.shape[0] != rows]
        if bad:
            raise RuntimeError(f"segKI GDN injection requires the GDN input projections "
                               f"replicated under TP (its forward slices per-rank head ranges "
                               f"out of the full blocks); sharded weights found for {bad}. "
                               f"Exclude linear_attn.in_proj_* from AutoTP sharding with SKIP "
                               f"layer specs (patterns like "
                               fr"r'.*\.linear_attn\.in_proj_qkv\.weight$', "
                               f"partition_type=skip).")

    _bind_backend(parent, "_ki_gdn_op", kernel_op, retired, _refresh_gdn, python_cache=True)
    parent._ki_gdn_conv_update = conv_update_with_weights
    parent._ki_gdn_conv_fn = conv_fn_with_weights
    parent._ki_gdn_scan = scan
    fwd = _fused_gdn_forward.__get__(parent, type(parent))

    # Keep the native forward so `_detect_child_cache_kwarg` can still read its
    # signature after `forward` is replaced by the `**kwargs` wrapper below.
    if getattr(parent, "_ki_orig_gdn_forward", None) is None:
        parent._ki_orig_gdn_forward = parent.forward
    parent.forward = fwd
    return True


_NATIVE_OP_LOAD_WHY = None

# Bumped whenever the backend's process-wide caches are emptied, which every
# model's injected forwards may read, not only the refreshed model's.
_BACKEND_GENERATION = 0


def segki_backend_generation() -> int:
    """How many times segKI's process-wide derived-weight caches were emptied."""
    return _BACKEND_GENERATION


def segki_injected(model: torch.nn.Module) -> bool:
    """Whether any installer registered derived weight state that needs refreshing in this model."""
    return any("_ki_refresh_fns" in module.__dict__ for module in model.modules())


def segki_graph_bindings(model: torch.nn.Module):
    """Track captured forwards separately from derived weights in one module traversal."""
    bindings = []
    modes = []
    has_cache = False
    for index, module in enumerate(model.modules()):
        state = module.__dict__
        modes.append(module.training)
        if "_ki_binding" in state:
            bindings.append((index, state["_ki_binding"]))
        elif "_ki_refresh_fns" in state:
            # Only callbacks without a binding can return an unknown backend.
            # Installed handles retire their own readers, including other models.
            bindings.append((index, segki_backend_generation()))
        has_cache = has_cache or "_ki_refresh_fns" in state
    return tuple(modes), tuple(bindings), has_cache


def segki_refresh(model: torch.nn.Module) -> None:
    """Drop or recompute every derived-weight cache after an in-place weight write.

    The injected forwards cache tensors derived from the weights (concat
    groups, sliced conv weights, fp32 gate constants, fp32 Q/K RMSNorm
    scales) keyed by weight identity/pointer. An arena or reshard sync that
    updates weights in place keeps those keys valid while the VALUES change,
    so the caches would serve stale copies mixed with fresh direct reads.
    Call this after every in-place weight update. Reinstalling a kernel
    can reuse the same backend and its pointer-keyed caches. If a new
    model may reuse a previous model's weight addresses, refresh after
    injection and before the first forward.

    Each registered callback refreshes local caches and may return backend handles.
    Distinct backend handles refresh their own caches via refresh_weights().
    Rollouts register replay streams so in-flight reads finish before cache retirement.
    """
    _refresh_at_boundary(model)


@contextmanager
def _refill_cache(owners, writes=(), layers=()):
    """Publish all affected caches together, including failures on stream completion."""
    # A backend can itself be a registered layer. Only a retired backend
    # belongs here; registering a layer does not drain its shared readers.
    backends = {}
    complete = False
    try:
        reads = []
        with _GRAPH_LOCK:
            for stream, (deps, fence) in tuple(_READS.items()):
                if fence.query():
                    del _READS[stream]
                elif not deps.isdisjoint(owners):
                    reads.append(fence)
        for fence in reads:
            fence.synchronize()
        for stream, fence in writes:
            if fence is stream:
                stream.synchronize()
            else:
                fence.wait()
        try:
            yield backends
        finally:
            stream = get_accelerator().current_stream()
            if stream is not None:
                stream.synchronize()
        complete = True
    finally:
        with _GRAPH_LOCK:
            for obj in itertools.chain(layers, backends.values()):
                key = id(obj)
                if complete:
                    _FAILED.pop(key, None)
                    _FAILED_OPAQUE.pop(key, None)
                else:
                    try:
                        _FAILED[key] = obj
                    except TypeError:
                        _FAILED_OPAQUE[key] = obj


class _Refresh:
    """A single reservation shared by all readers blocking this writer."""

    def __init__(self, model):
        self.model = model
        self.layers = [m for m in model.modules() if "_ki_refresh_fns" in vars(m)]
        access = _CacheAccess(self.layers)
        self.owners = access.owners
        self.reserved = access.mutable - {None}
        self.releases = set()
        self.writes = {}
        self.waiting = set()
        for root, request in _TP_ROLLOUTS.items():
            if root == id(model) or request.access.conflicts(access):
                self.waiting.add(request)
                if not request.protected:
                    for reads in tuple(_GRAPH_READERS):
                        if reads.root == root:
                            reads.retire()

    def run(self):
        with _REFRESH_LOCK:
            try:
                with _refill_cache(self.owners, self.writes.items(), self.layers) as backends:
                    _refresh(self.model, self.layers, backends)
            finally:
                with _GRAPH_LOCK:
                    del _UPDATES[id(self.model)]
                    for release in self.releases:
                        release()


def _refresh_at_boundary(model, release=None):
    with _REFRESH_LOCK:
        with _GRAPH_LOCK:
            update = _UPDATES.get(id(model))
            queued = update is not None
            if not queued:
                update = _UPDATES[id(model)] = _Refresh(model)
            if release is not None:
                update.releases.add(release)
            if queued or update.waiting:
                # The latest event on each stream includes all earlier writes.
                stream = get_accelerator().current_stream()
                if stream is not None:
                    update.writes[stream] = _record_event(stream)
                return
        update.run()


def _refresh(model, layers, backends):
    # Decode graphs that captured the dropped tensors key on this to recapture.
    model._ki_refresh_generation = getattr(model, "_ki_refresh_generation", 0) + 1
    requested = {}
    for module in layers:
        _retire(module)
        # A module callback can refill a shared buffer before it returns
        # its handles. Close those readers before invoking the callback.
        for attr in module.__dict__.get("_ki_backend_attrs", ()):
            op = getattr(module, attr)
            if _has_backend_cache(op) and id(op) not in backends:
                _retire(op, backend=True)
                backends[id(op)] = op
        for refresh in module._ki_refresh_fns:
            handles = refresh(module)
            if handles is not None:
                for op in handles:
                    # Distinct handles can compare equal or be unhashable.
                    requested[id(op)] = op
    for op in requested.values():
        _refresh_backend(op, backends)


def _load_native_op():
    """Best-effort load of the segment-KI native op; None → composite.

    Ask the accelerator whether it registers this builder — the kernels are
    CUDA source today, so other backends answer NotImplemented and skip the
    futile JIT attempt, while a backend that implements the op later is
    picked up automatically. A registered builder whose JIT toolchain is
    unusable on this host falls back instead of raising through rollout
    construction. The fallback reason is logged once so users can tell
    which path is running."""
    global _NATIVE_OP_LOAD_WHY
    from deepspeed.accelerator import get_accelerator
    import logging
    logger = logging.getLogger(__name__)
    try:
        builder = get_accelerator().get_op_builder("FusedGLUBuilder")
    except Exception as e:
        _NATIVE_OP_LOAD_WHY = f"builder lookup failed: {e}"
        logger.warning("segment-KI native op disabled (%s); using composite fallback", _NATIVE_OP_LOAD_WHY)
        return None
    if builder is None or builder.__name__ == "NotImplementedBuilder":
        _NATIVE_OP_LOAD_WHY = f"accelerator registers no FusedGLUBuilder ({builder.__name__ if builder else 'None'})"
        logger.warning("segment-KI native op disabled (%s); using composite fallback", _NATIVE_OP_LOAD_WHY)
        return None
    try:
        return builder().load()
    except Exception as e:
        _NATIVE_OP_LOAD_WHY = f"JIT load failed: {e}"
        logger.warning("segment-KI native op disabled (%s); using composite fallback", _NATIVE_OP_LOAD_WHY)
        return None


def _refresh_glu(module: torch.nn.Module):
    return (getattr(module, "_ki_dual_op", None), )


@_serialize_graph_updates
def apply_segment_ki(model: torch.nn.Module) -> dict:
    """Install segment kernels on ``model`` (post-AutoTP, pre-generate).

    Uses the native CUDA op when a non-cpu accelerator backend is active;
    falls back to the torch composite reference otherwise.

    Returns a small report so callers (tests, journals) can assert what was
    found and replaced without introspecting the module tree again.
    """
    kernel_op = _load_native_op()

    report = {"backend": "cuda" if kernel_op is not None else "composite"}

    refreshed = {}
    segments = find_glu_segments(model)
    replaced = 0
    glu_op = kernel_op if hasattr(kernel_op, "grouped_linear") else None
    for seg in segments:
        _bind_backend(seg.parent, "_ki_dual_op", glu_op, refreshed, _refresh_glu)
        seg.parent.forward = _dual_weight_glu_forward.__get__(seg.parent, type(seg.parent))
        replaced += 1
    report["fused_glu"] = {"segments_found": len(segments), "segments_replaced": replaced}

    gdn_segments = find_gdn_segments(model)
    gdn_replaced = sum(1 for seg in gdn_segments if _install_gdn_segment(seg, kernel_op, refreshed))
    report["fused_gdn"] = {"segments_found": len(gdn_segments), "segments_replaced": gdn_replaced}

    return report


# ─── Custom b=1 decode attention: replace SDPA in full-attention layers ───


def _decode_attn_forward(self,
                         hidden_states,
                         position_embeddings=None,
                         attention_mask=None,
                         past_key_values=None,
                         **kwargs):
    """Replacement forward for full-attention layers: run the custom
    decode_attn kernel at b=1, seq_len=1 instead of SDPA-with-mask (which
    falls into the slow mem_efficient backend against the full-width static
    cache buffer).

    Everything except the attention core is a verbatim replay of the HF
    forward (q_proj 2x-wide gate split, per-head q/k norms, RoPE, KV cache
    update, gate multiply, o_proj), so numerics match the original path.
    The kernel reads the valid KV length from the same GPU-resident
    write_pos tensor the cache update writes through, keeping the whole
    step CUDA-graph replayable."""
    # Transformers >= 5.24 passes `cache=` instead of `past_key_values=`;
    # normalize it up front so both the fused path and the positional fallback
    # to `_ki_orig_attn_forward` work across Transformers versions without
    # triggering duplicate `cache` arguments.
    past_key_values = kwargs.pop("cache", past_key_values)
    if (hidden_states.shape[1] > 1 or hidden_states.dtype is not torch.bfloat16 or not hidden_states.is_contiguous()
            or past_key_values is None or getattr(self, "_ki_attn_op", None) is None
            or getattr(self, "_ki_prompt_padded", False)
            or getattr(past_key_values, "_write_position", None) is not self._ki_write_pos):
        # Prefill, a non-graph cache (e.g. DynamicCache
        # inside module.generate), or a padded prompt: the original forward
        # is the correct path. The kernel attends every cached slot up to
        # write_pos unconditionally, so padded prompt positions would leak
        # into the softmax; SDPA masks them natively via attention_mask.
        return self._ki_orig_attn_forward(hidden_states, position_embeddings, attention_mask, past_key_values,
                                          **kwargs)

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    # b=1: flat GEMV; 1 < b <= 32: grouped WMMA (both via grouped_linear)
    # grouped kernel (same weights, one launch); larger batches use the
    # projections as-is.
    batch = hidden_states.shape[0]
    qkv_op = getattr(self, "_ki_qkv_op", None)
    # every branch yields the raw (pre-norm, pre-rope) flat K/V so the
    # fused-K path can hand them to the kernel
    if qkv_op is not None and hasattr(qkv_op, "grouped_linear"):
        # single dispatcher entry; the backend routes by batch internally.
        # The projections are static across the rollout — cache the
        # concatenated weight so one wide GEMM replaces three skinny ones.
        cw = getattr(self, "_ki_attn_cat_w", None)
        if cw is None or cw[0] is not self.q_proj.weight:
            cw = (self.q_proj.weight, torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight]))
            self._ki_attn_cat_w = cw
        fused = qkv_op.grouped_linear(hidden_states.reshape(-1, hidden_states.shape[-1]), [cw[1]], False)[0]
        if fused.dim() == 1:
            fused = fused.view(1, -1)  # flat GEMV path returns [N] for M=1
        qn, kn = self.q_proj.weight.shape[0], self.k_proj.weight.shape[0]
        # decode_attn needs contiguous k/v; the tiny materialization (B*k_dims
        # bf16) is far cheaper than the two extra GEMM launches it replaces
        q_out = fused[:, :qn]
        k_flat = fused[:, qn:qn + kn].contiguous()
        v_flat = fused[:, qn + kn:].contiguous()
        query_states, gate = torch.chunk(q_out.reshape(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
    elif qkv_op is not None and batch == 1:
        # One GEMV launch over q/k/v weights directly — replaces the
        # three separate F.linear launches. q_proj keeps its 2x-wide
        # query|gate layout, so the gate split below is unchanged from HF.
        q_out, k_flat, v_flat = qkv_op.grouped_linear(hidden_states.view(-1),
                                                      [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight],
                                                      False)
        query_states, gate = torch.chunk(q_out.view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
    elif qkv_op is not None:
        q_out, k_flat, v_flat = qkv_op.grouped_linear(hidden_states.reshape(-1, hidden_states.shape[-1]),
                                                      [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight],
                                                      False)
        query_states, gate = torch.chunk(q_out.view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
    else:
        query_states, gate = torch.chunk(self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2),
                                         2,
                                         dim=-1)
        k_flat = self.k_proj(hidden_states).reshape(batch, -1)
        v_flat = self.v_proj(hidden_states).reshape(batch, -1)

    num_q_heads, num_kv_heads, head_dim = self._ki_num_q_heads, self._ki_num_kv_heads, self.head_dim
    batch = hidden_states.shape[0]
    out = torch.empty(batch, num_q_heads, head_dim, dtype=hidden_states.dtype, device=hidden_states.device)
    fuse_q = getattr(self, "_ki_q_norm_w", None) is not None
    fuse_k = fuse_q and getattr(self, "_ki_k_norm_w", None) is not None
    if fuse_k:
        # The kernel norms + ropes K and writes both K/V cache slots itself;
        # skip the eager k_norm, rope helper, and cache update. Cache tensors
        # are taken directly (update() would only copy what the kernel writes).
        slot = past_key_values._layers[self.layer_idx]
        key_states = slot.keys
        value_states = slot.values
    else:
        key_states = self.k_norm(k_flat.view(hidden_shape)).transpose(1, 2)
        value_states = v_flat.view(hidden_shape).transpose(1, 2)
        # K keeps the eager norm + RoPE (the cache stores post-rope keys from
        # prefill, so the kernel cannot re-derive them); the q side's norm,
        # partial RoPE, and output gate are fused into the decode_attn kernel.
        # The model uses partial RoPE (rotary_dim < head_dim), so K rides the
        # upstream helper verbatim — only its output is kept.
        cos, sin = position_embeddings
        _, key_states = self._ki_rope(query_states, key_states, cos, sin)
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    if fuse_q:
        # chunk() leaves query strided ([q|gate] interleaved layout); the
        # kernel indexes packed memory, so materialize it explicitly
        query_states = query_states.reshape(batch, num_q_heads, head_dim)
        gate = gate.reshape(batch, num_q_heads, head_dim)
        self._ki_attn_op.decode_attn(
            query_states,
            key_states,
            value_states,
            self._ki_write_pos,
            out,
            num_q_heads,
            num_kv_heads,
            head_dim,
            key_states.shape[2],
            q_norm_w=self._ki_q_norm_w,
            cos_t=self._ki_cos_t,
            sin_t=self._ki_sin_t,
            gate=gate,
            k_raw=(k_flat.reshape(batch, num_kv_heads, head_dim) if fuse_k else key_states.new_empty(0)),
            v_raw=(v_flat.reshape(batch, num_kv_heads, head_dim) if fuse_k else key_states.new_empty(0)),
            k_norm_w=(self._ki_k_norm_w if fuse_k else key_states.new_empty(0)),
            eps=self.q_norm.eps,
            rope_dim=self._ki_cos_t.shape[-1])
    else:
        self._ki_attn_op.decode_attn(query_states.reshape(batch, num_q_heads, head_dim), key_states, value_states,
                                     self._ki_write_pos, out, num_q_heads, num_kv_heads, head_dim, key_states.shape[2])

    attn_output = out.view(*input_shape, -1)
    return self.o_proj(attn_output), None


def _refresh_lm_head(module: torch.nn.Module):
    return (getattr(module, "_ki_gemm_op", None), )


@_serialize_graph_updates
def install_lm_head(model: torch.nn.Module, kernel_op) -> int:
    """Route lm_head decode batches of 16..32 through the grouped kernel.

    cuBLAS reaches only ~490 GB/s on the M=32, N=vocab lm_head shape; the
    grouped kernel's weight-streaming tiles do better. Weights are read
    in place (no copies); the grad path keeps the original Linear.
    """
    lm = getattr(model, "lm_head", None)
    if lm is None or not hasattr(lm, "weight"):
        return 0
    if kernel_op is None or not hasattr(kernel_op, "grouped_linear"):
        return 0
    if lm.weight.dtype is not torch.bfloat16 or lm.bias is not None:
        return 0
    # vocab-parallel lm_head wrappers carry gather/allreduce semantics in
    # their forward; a plain-GEMM patch would silently drop the collective and
    # decode a shard of the vocabulary (VocabParallelLinear subclasses the
    # collective-bearing LinearLayer, not LinearAllreduce, so it needs its own
    # guard)
    if carries_collective(lm) or getattr(lm, "is_vocab_parallel_lm_head", False):
        return 0
    # Only the ranks of the model's tensor-parallel group hold the same hidden
    # states, so the vocabulary is split over that group; a model without
    # collectives is unsharded and keeps the whole head on every rank.
    collective = next((m for m in model.modules() if carries_collective(m)), None)
    tp_rank, tp = _tp_rank_and_size(collective) if collective is not None else (0, 1)
    tp_group = collective.mp_group if tp > 1 else None

    def _lm_forward(self, hidden_states):
        b = hidden_states.shape[0]
        if hidden_states.dim() == 3 and hidden_states.shape[1] == 1:
            # Vocab-parallel decode: each rank GEMMs its contiguous half of
            # the (replicated) weight — half the weight traffic — and the
            # rank-ordered all-gather reassembles full logits for argmax
            # and sampling alike; downstream sees identical semantics.
            import deepspeed.comm as dist
            x2 = hidden_states.reshape(b, -1)
            if tp > 1 and self.weight.shape[0] % tp == 0:
                half = self.weight.shape[0] // tp
                w_loc = self.weight[tp_rank * half:(tp_rank + 1) * half]
                if not torch.is_grad_enabled() and 16 <= b <= 32 and x2.is_contiguous():
                    loc = self._ki_gemm_op.grouped_linear(x2, [w_loc], False)[0]
                else:
                    loc = torch.nn.functional.linear(x2, w_loc)
                parts = [torch.empty_like(loc) for _ in range(tp)]
                dist.all_gather(parts, loc.contiguous(), group=tp_group)
                return torch.cat(parts, dim=-1).view(b, 1, -1)
            if (not torch.is_grad_enabled() and 16 <= b <= 32 and hidden_states.is_contiguous()):
                out = self._ki_gemm_op.grouped_linear(x2, [self.weight], False)[0]
                return out.view(b, 1, -1)
        return torch.nn.functional.linear(hidden_states, self.weight, self.bias)

    _bind_backend(lm, "_ki_gemm_op", kernel_op, {}, _refresh_lm_head)
    lm._ki_tp_group = tp_group
    lm.forward = _lm_forward.__get__(lm, type(lm))
    return 1


def _validate_qwen3_5_decode_attention(module) -> bool:
    """Validate that a Qwen3.5 attention module matches the semantic and structural
    contract required by the segKI decode_attn kernel:
    - Exposes q_proj, k_proj, v_proj, o_proj with weights
    - Exposes per-head q_norm, k_norm modules
    - Uses supported head_dim in (64, 128, 256)
    - Has 2x-wide gated query layout: q_out == 2 * o_in
    - Integer head counts matching projection shapes
    - Integer GQA ratio (any value; the kernel maps warps to KV chunks, not to
      query heads per KV head)
    - Config layer_types is 'full_attention' if specified
    """
    projections = [getattr(module, name, None) for name in ("q_proj", "k_proj", "v_proj", "o_proj")]
    # duck-typed projection check: AutoTP replaces nn.Linear with a
    # LinearLayer wrapper that still exposes .weight
    if not all(hasattr(p, "weight") and p.weight is not None for p in projections):
        return False
    if not all(isinstance(getattr(module, name, None), torch.nn.Module) for name in ("q_norm", "k_norm")):
        return False
    head_dim = getattr(module, "head_dim", None)
    if head_dim not in (64, 128, 256):
        return False

    q_out = projections[0].weight.shape[0]
    kv_out = projections[1].weight.shape[0]
    o_in = projections[3].weight.shape[1]
    if q_out != 2 * o_in:
        return False

    num_q_heads = q_out // (2 * head_dim)
    num_kv_heads = kv_out // head_dim
    if num_q_heads * head_dim * 2 != q_out or num_kv_heads * head_dim != kv_out:
        return False
    if num_kv_heads == 0 or num_q_heads % num_kv_heads != 0:
        return False

    layer_types = getattr(getattr(module, "config", None), "layer_types", None)
    layer_idx = getattr(module, "layer_idx", None)
    if layer_types is not None and layer_idx is not None and layer_types[layer_idx] != "full_attention":
        return False

    return True


SUPPORTED_ATTENTION = {}
try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention
    SUPPORTED_ATTENTION[Qwen3_5Attention] = _validate_qwen3_5_decode_attention
except ImportError:
    pass

try:
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeAttention
    SUPPORTED_ATTENTION[Qwen3_5MoeAttention] = _validate_qwen3_5_decode_attention
except ImportError:
    pass


def _refresh_decode_attention(module: torch.nn.Module):
    module.__dict__.pop("_ki_attn_cat_w", None)
    # A missing scale means fusion for that side was disabled at installation.
    for cache_attr, norm_attr in (("_ki_q_norm_w", "q_norm"), ("_ki_k_norm_w", "k_norm")):
        if module.__dict__.get(cache_attr) is not None:
            norm_weight = getattr(getattr(module, norm_attr, None), "weight", None)
            if isinstance(norm_weight, torch.Tensor):
                setattr(module, cache_attr, (1.0 + norm_weight.detach().float()).contiguous())
    return (getattr(module, "_ki_attn_op", None), getattr(module, "_ki_qkv_op", None))


@_serialize_graph_updates
def install_decode_attention(model: torch.nn.Module,
                             write_pos: torch.Tensor,
                             kernel_op,
                             cos_table: torch.Tensor = None,
                             sin_table: torch.Tensor = None) -> int:
    """Patch full-attention layers to use the custom decode_attn kernel.

    Only injects into attention implementations explicitly registered in
    SUPPORTED_ATTENTION (such as Qwen3.5 dense and MoE gated attention:
    Qwen3_5Attention, Qwen3_5MoeAttention). Unknown classes (including dense
    Qwen3 or custom subclasses) remain untouched. For registered classes,
    validates projection shapes, head dimensions, and kernel requirements
    before patching. Returns the patched count; layers whose configuration
    or GQA ratio the kernel cannot serve are left native."""
    if kernel_op is None or not hasattr(kernel_op, "decode_attn"):
        return 0
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    except ImportError:
        try:
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import apply_rotary_pos_emb
        except ImportError:
            return 0

    refreshed = {}
    patched = 0
    for module in model.modules():
        validator = SUPPORTED_ATTENTION.get(type(module))
        if validator is None:
            continue
        if not validator(module):
            continue

        head_dim = module.head_dim
        projections = [getattr(module, name, None) for name in ("q_proj", "k_proj", "v_proj", "o_proj")]
        q_out = projections[0].weight.shape[0]
        kv_out = projections[1].weight.shape[0]
        num_q_heads = q_out // (2 * head_dim)
        num_kv_heads = kv_out // head_dim

        if getattr(module, "_ki_orig_attn_forward", None) is None:
            module._ki_orig_attn_forward = module.forward
        # Fused q-side preprocessing inputs: the (1+w) norm scale and the
        # full-length RoPE tables (indexable by the GPU-resident position,
        # so replays stay graph-safe). Missing tables disable the fusion.
        _retire(module)
        # A new capture can see different views of the same Q/K/V parameters.
        module.__dict__.pop("_ki_attn_cat_w", None)
        module._ki_q_norm_w = (1.0 +
                               module.q_norm.weight.detach().float()).contiguous() if cos_table is not None else None
        module._ki_k_norm_w = (1.0 +
                               module.k_norm.weight.detach().float()).contiguous() if cos_table is not None else None
        module._ki_cos_t = cos_table
        module._ki_sin_t = sin_table
        _bind_backend(module, "_ki_attn_op", kernel_op, refreshed, _refresh_decode_attention, python_cache=True)
        # The fused QKV kernel consumes weights only; biased projections would lose their bias.
        unbiased_qkv = all(p.bias is None for p in projections[:3])
        qkv_op = kernel_op if (hasattr(kernel_op, "grouped_linear") and unbiased_qkv) else None
        _bind_backend(module, "_ki_qkv_op", qkv_op, refreshed, _refresh_decode_attention, python_cache=True)
        module._ki_write_pos = write_pos
        module._ki_rope = apply_rotary_pos_emb
        module._ki_num_q_heads = num_q_heads
        module._ki_num_kv_heads = num_kv_heads
        module.forward = _decode_attn_forward.__get__(module, type(module))
        patched += 1
    return patched


# ─── Fused residual-add + RMSNorm in the decoder-layer forward ───


def _detect_child_cache_kwarg(child, default_kwarg: str) -> str:
    """Return the cache keyword name expected by ``child.forward`` (``cache``
    on Transformers >= 5.24, otherwise ``default_kwarg``)."""
    fn = (getattr(child, "_ki_orig_attn_forward", None) or getattr(child, "_ki_orig_gdn_forward", None)
          or getattr(child, "forward", None))
    if fn is None:
        return default_kwarg
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return default_kwarg
    return "cache" if "cache" in params else default_kwarg


def _fused_norm_layer_forward(self,
                              hidden_states,
                              position_embeddings,
                              attention_mask=None,
                              position_ids=None,
                              past_key_values=None,
                              **kwargs):
    """Replacement forward for decoder layers at b=1, seq_len=1: the
    post-attention residual-add + RMSNorm pair runs through the
    fused_add_norm kernel (one launch updates the residual stream in-place
    and produces the normalized MLP input) instead of two launches. The
    pre-attention norm stays native — the HF layer normifies the raw hidden
    state there, with no add to fuse — and the final post-MLP add stays a
    plain add for the same reason. Attention and MLP are called unchanged,
    so attention-level patches (decode_attn / grouped_linear) still apply."""
    # Transformers >= 5.24 passes `cache=` instead of `past_key_values=`;
    # normalize it up front for the positional fallback to
    # `_ki_orig_layer_forward` and dispatch to child attention using the
    # child's expected cache keyword so native Transformers >= 5.24 children
    # keep receiving `cache=`.
    use_cache_kwarg = "cache" in kwargs
    past_key_values = kwargs.pop("cache", past_key_values)
    if (hidden_states.shape[1] > 1 or hidden_states.dtype is not torch.bfloat16 or not hidden_states.is_contiguous()
            or getattr(self, "_ki_norm_op", None) is None or torch.is_grad_enabled()):
        # Prefill, a non-graph path, or any grad-enabled
        # forward: the original forward is the correct path. fused_add_norm
        # has no autograd registration and mutates the residual stream
        # in-place, so a training step through it would silently lose the
        # residual/norm gradients (the kernel's win is decode-only).
        return self._ki_orig_layer_forward(hidden_states, position_embeddings, attention_mask, position_ids,
                                           past_key_values, **kwargs)

    op = self._ki_norm_op
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    if self.block_type == "linear_attention":
        cache_kwarg = getattr(self, "_ki_child_cache_kwarg", "cache" if use_cache_kwarg else "cache_params")
        hidden_states = self.linear_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            **{cache_kwarg: past_key_values},
            **kwargs,
        )
    else:
        cache_kwarg = getattr(self, "_ki_child_cache_kwarg", "cache" if use_cache_kwarg else "past_key_values")
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            **{cache_kwarg: past_key_values},
            **kwargs,
        )

    # fused_add_norm mutates its first argument in-place into the new
    # residual stream and returns the normalized input to the MLP — keep
    # both handles, the final add must go through the residual stream.
    # The 1+w scale is recomputed from the live Parameter on every call:
    # HF's norm multiplies by 1+weight, the kernel by its weight argument
    # directly. During capture the add becomes part of the graph, so replay
    # reads the parameter's memory and reflects post-training values.
    new_residual = hidden_states
    postattn_scale = torch.add(1.0, self.post_attention_layernorm.weight).contiguous()
    mlp_input = op.fused_add_norm(new_residual, residual, postattn_scale, self.post_attention_layernorm.eps)
    hidden_states = self.mlp(mlp_input)
    hidden_states = hidden_states + new_residual

    return hidden_states


def _refresh_fused_norm(module: torch.nn.Module):
    return (getattr(module, "_ki_norm_op", None), )


@_serialize_graph_updates
def install_fused_norm(model: torch.nn.Module, kernel_op) -> int:
    """Patch decoder layers to use fused_add_norm at b=1 decode.

    Detection is structural (block_type + mlp + both layernorms), so it
    covers full-attention and linear-attention layers alike. Returns the
    patched count."""
    if kernel_op is None or not hasattr(kernel_op, "fused_add_norm"):
        return 0
    refreshed = {}
    patched = 0
    for module in model.modules():
        norms = [getattr(module, name, None) for name in ("input_layernorm", "post_attention_layernorm")]
        if not all(isinstance(n, torch.nn.Module) and hasattr(n, "weight") and hasattr(n, "eps") for n in norms):
            continue
        if getattr(module, "block_type", None) not in ("linear_attention", "full_attention"):
            continue
        if getattr(module, "_ki_orig_layer_forward", None) is None:
            module._ki_orig_layer_forward = module.forward
        if module.block_type == "linear_attention":
            child = getattr(module, "linear_attn", None)
            default_kwarg = "cache_params"
        else:
            child = getattr(module, "self_attn", None)
            default_kwarg = "past_key_values"
        module._ki_child_cache_kwarg = _detect_child_cache_kwarg(child, default_kwarg)
        _bind_backend(module, "_ki_norm_op", kernel_op, refreshed, _refresh_fused_norm)
        module.forward = _fused_norm_layer_forward.__get__(module, type(module))
        patched += 1
    return patched
