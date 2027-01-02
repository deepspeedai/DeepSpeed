# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""The regions that two processes exchange under a set of plans, packed into one stream per direction.

A plan is a list of strided regions, often thousands per process, so handling them one by one costs a few device
operations each, however small they are. Here the regions of one (sender, receiver) pair are packed back to back, in
the executor's order, and cut into windows of bounded size. Both ends derive the same windows from the plans, so the
same element has the same place on both, whatever the layouts of their shards are, and a few operations compare or
digest a whole window.
"""

import functools
import itertools
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

import deepspeed.comm as dist

from .affine_transfer import TransferPlan
from .affine_transfer_copy import fused_copies
from .affine_transfer_executor import (AffineTransferExecutionError, StagingBudget, TransferEndpoints, TransferRequest,
                                       _buffer_layout, _indexed_operations, _operation_region, _packed_rounds,
                                       _validate_buffers)

__all__ = ['BoundStreams', 'BoundWindow', 'PeerStreams', 'exchange']

# Large enough that a few operations per window cost less than the bytes in it, and small enough to hold twice.
WINDOW_BYTES = 64 << 20


class PeerStreams:
    """Which regions this ``process`` sends to and receives from each peer, by window.

    ``outgoing[peer]`` and ``incoming[peer]`` are lists of windows, each ``([(plan index, operation, first element)],
    elements)``. ``local`` are the windows of the regions whose source and target are both on this process.
    """

    def __init__(self, plans: Sequence[TransferPlan], endpoints: TransferEndpoints, dtype: torch.dtype, process: int):
        self.endpoints, self.dtype, self.process = endpoints, dtype, process
        element_size = torch.empty(0, dtype=dtype).element_size()
        outgoing, incoming, local = {}, {}, []
        for item, operation in _indexed_operations(plans, endpoints, StagingBudget(WINDOW_BYTES), element_size):
            sender, receiver = operation.from_process, operation.to_process
            if sender == receiver == process:
                local.append((item, operation))
            elif sender == process:
                outgoing.setdefault(receiver, []).append((item, operation))
            elif receiver == process:
                incoming.setdefault(sender, []).append((item, operation))
        window_elements = WINDOW_BYTES // element_size
        self.outgoing = {peer: _packed_rounds(outgoing[peer], window_elements) for peer in sorted(outgoing)}
        self.incoming = {peer: _packed_rounds(incoming[peer], window_elements) for peer in sorted(incoming)}
        self.local = _packed_rounds(local, window_elements)

    def scratch(self, device) -> torch.Tensor:
        """A buffer that holds any one window."""
        every = itertools.chain(self.local, *self.outgoing.values(), *self.incoming.values())
        return torch.empty(max((elements for _, elements in every), default=0), dtype=self.dtype, device=device)


class BoundWindow(NamedTuple):
    """One window of a stream over this process's shards."""
    packed: torch.Tensor
    copy_in: Callable[[], None]
    copy_out: Optional[Callable[[], None]]

    def pack(self) -> torch.Tensor:
        """Copy the regions into the scratch buffer, which every window shares, and return the part they fill."""
        self.copy_in()
        return self.packed

    def unpack(self) -> None:
        """Copy the scratch buffer back into the regions, which must be of a target."""
        self.copy_out()


class BoundStreams:
    """``streams`` over the shards of ``requests``, ready to pack: the regions' addresses are worked out once.

    It holds the shards, so it must go before their memory can be freed, and it is valid as long as they stay where
    they are; see :meth:`holds`. Shards that the executor would refuse raise its ``AffineTransferExecutionError`` here.
    """

    def __init__(self, streams: PeerStreams, requests: Sequence[TransferRequest], device):
        for request in requests:
            if request.preflight_error is not None:
                raise AffineTransferExecutionError(request.preflight_error)
            _validate_buffers(request.plan, request.source_buffers, request.target_buffers, streams.dtype,
                              torch.device(device), streams.endpoints, streams.process)
        self._streams, self.requests = streams, requests
        self._layout = _buffer_layout(requests)
        self.scratch = streams.scratch(device)
        self.outgoing = {
            peer: bind_windows(windows, requests, self.scratch, source=True)
            for peer, windows in streams.outgoing.items()
        }
        self.incoming = {
            peer: bind_windows(windows, requests, self.scratch, source=False)
            for peer, windows in streams.incoming.items()
        }

    @functools.cached_property
    def local(self) -> Tuple[List[BoundWindow], List[BoundWindow]]:
        """The windows of what stays on this process, over its source shards and over its target shards."""
        windows = self._streams.local
        return (bind_windows(windows, self.requests, self.scratch,
                             source=True), bind_windows(windows, self.requests, self.scratch, source=False))

    @functools.cached_property
    def copy_local(self) -> Callable[[], None]:
        """Copies what stays on this process from source to target, without the scratch buffer."""
        sides = (False, True)
        return fused_copies([
            tuple(_operation_region(self.requests, item, operation, self._streams.dtype, source) for source in sides)
            for entries, _ in self._streams.local for item, operation, _ in entries
        ])

    def holds(self, requests: Sequence[TransferRequest]) -> bool:
        """Whether ``requests`` have the same buffers, at the same addresses, as the ones bound here."""
        return _buffer_layout(requests) == self._layout


def bind_windows(windows, requests: Sequence[TransferRequest], scratch: torch.Tensor,
                 source: bool) -> List[BoundWindow]:
    """``windows`` over the source or the target shards of ``requests``, packed at the start of ``scratch``."""
    bound = []
    for entries, elements in windows:
        pairs = []
        for item, operation, first in entries:
            region = _operation_region(requests, item, operation, scratch.dtype, source)
            pairs.append((scratch[first:first + operation.elements].view(operation.chunk_shape), region))
        # A source is only read.
        copy_out = None if source else fused_copies([(region, packed) for packed, region in pairs])
        bound.append(BoundWindow(scratch[:elements], fused_copies(pairs), copy_out))
    return bound


def exchange(outgoing: Dict[int, torch.Tensor], incoming: Dict[int, torch.Tensor], group=None) -> None:
    """Send ``outgoing[peer]`` to and receive ``incoming[peer]`` from every peer, a rank of ``group``, in one batch.

    Empty tensors are skipped, so both ends must know the sizes.
    """
    operations = []
    # Sends first, as in calibrate_links: oneCCL hangs on a group call that starts with a receive.
    for direction, buffers in ((dist.isend, outgoing), (dist.irecv, incoming)):
        for peer, buffer in buffers.items():
            if buffer.numel():
                rank = dist.get_global_rank(group, peer) if group is not None else peer
                operations.append(dist.P2POp(direction, buffer, rank, group=group))
    if operations:
        for handle in dist.batch_isend_irecv(operations):
            handle.wait()
