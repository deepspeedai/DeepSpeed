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

import itertools
from typing import Callable, Dict, List, NamedTuple, Sequence

import torch

import deepspeed.comm as dist

from .affine_transfer import TransferPlan
from .affine_transfer_copy import fused_copies
from .affine_transfer_executor import (StagingBudget, TransferEndpoints, TransferRequest, _buffer_layout,
                                       _indexed_operations, _operation_region, _packed_rounds)

__all__ = ['BoundStreams', 'BoundWindow', 'PeerStreams', 'exchange']

# Large enough that a few operations per window cost less than the bytes in it, and small enough to hold twice.
WINDOW_BYTES = 64 << 20


class PeerStreams:
    """Which regions this ``process`` sends to and receives from each peer, by window.

    ``outgoing[peer]`` and ``incoming[peer]`` are lists of windows, each ``([(plan index, operation, first element)],
    elements)``. ``local`` are the windows of the regions whose source and target are both on this process.
    """

    def __init__(self, plans: Sequence[TransferPlan], endpoints: TransferEndpoints, dtype: torch.dtype, process: int):
        self.dtype = dtype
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

    def pack(self) -> torch.Tensor:
        """Copy the regions into the scratch buffer, which every window shares, and return the part they fill."""
        self.copy_in()
        return self.packed


class BoundStreams:
    """``streams`` over the shards of ``requests``, ready to pack: the regions' addresses are worked out once.

    It holds the shards, so it must go before their memory can be freed, and it is valid as long as they stay where
    they are; see :meth:`holds`. The shards must be ones that the executor accepts, as after a transfer of ``requests``.

    ``local`` are the windows of what stays on this process, over its source shards and over its target shards.
    """

    def __init__(self, streams: PeerStreams, requests: Sequence[TransferRequest], device):
        self._layout = _buffer_layout(requests)
        scratch = streams.scratch(device)
        self.outgoing = {
            peer: bind_windows(windows, requests, scratch, source=True)
            for peer, windows in streams.outgoing.items()
        }
        self.incoming = {
            peer: bind_windows(windows, requests, scratch, source=False)
            for peer, windows in streams.incoming.items()
        }
        self.local = [bind_windows(streams.local, requests, scratch, source) for source in (True, False)]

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
        bound.append(BoundWindow(scratch[:elements], fused_copies(pairs)))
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
