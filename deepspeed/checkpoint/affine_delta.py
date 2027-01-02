# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Repeating a transfer by sending only the elements that changed since the last time.

Between two small optimizer steps most bf16 weights round to the same bits. Each sender keeps a copy of its shards as
they were at the last sync. It compares every window of its streams (:mod:`~deepspeed.checkpoint.affine_streams`) with
that copy, and sends the positions and the values of the elements that differ. The receiver writes them into its own
window, which is the same stream of elements in another layout.

An element that is not sent must already be right on the receiver, so after writing, every window of the target is
digested and compared with the sender's digest. Each run takes the digest's next turn, so that an error whose digest
happens to be right does not stay. See #9026, section 4.
"""

import dataclasses
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import torch

import deepspeed.comm as dist

from .affine_digest import digest_length, stream_digest
from .affine_streams import BoundStreams, PeerStreams, bind_windows, exchange
from .affine_transfer_copy import fused_copies
from .affine_transfer_executor import AffineTransferExecutionError

__all__ = ['DeltaResult', 'DeltaTransfer']

# Why the targets are not up to date after a run. The processes agree on the one that comes last here.
_REASONS = (None, 'too many changes', 'a shard cannot be used', 'digests differ')
_TOO_MANY, _UNUSABLE, _DIFFERS = 1, 2, 3

# The place of a changed element in its window, which has far fewer than 2**31 elements.
_POSITION = torch.int32
_SAME_SIZE_INT = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


class DeltaResult(NamedTuple):
    """What one run did on this process. With a ``reason``, the targets are not up to date and need a full transfer."""
    changed_elements: int = 0
    sent_bytes: int = 0
    received_bytes: int = 0
    reason: Optional[str] = None


class _Changes(NamedTuple):
    """What one process sends one peer."""
    # Per window, how many elements changed, and then the digests of all windows.
    header: torch.Tensor
    # The changed elements of all windows: their places in their windows, and their values.
    positions: torch.Tensor
    values: torch.Tensor


class DeltaTransfer:
    """Brings targets up to date that hold what the sources held at the last sync.

    ``streams`` are this process's, over ``group``. After every full transfer all processes call :meth:`remember`, and
    :meth:`run` then replaces the next one. The copy of the source shards costs their size once more.
    """

    def __init__(self, streams: PeerStreams, device, group=None):
        self._streams, self._device, self._group = streams, device, group
        self._turn = 0  # the same on every process, since run() is collective
        self.forget()

    @property
    def ready(self) -> bool:
        """Whether there is a last sync to compare with."""
        return self._previous is not None

    def forget(self) -> None:
        """Drop the copy of the last sync."""
        self._previous: Optional[Dict[str, torch.Tensor]] = None
        self._previous_windows = {}
        self._remembered: Optional[BoundStreams] = None
        self._copy_sources: Optional[Callable[[], None]] = None

    def remember(self, bound: BoundStreams) -> None:
        """Take the source shards of ``bound`` as what every target holds."""
        if self._previous is None:
            self._previous = {name: shard.detach().clone() for name, shard in _sources(bound)}
            requests = []
            for request in bound.requests:
                buffers = dict.fromkeys(request.source_buffers, self._previous.get(request.key))
                requests.append(dataclasses.replace(request, source_buffers=buffers))
            scratch = self._streams.scratch(self._device)
            self._previous_windows = {
                peer: bind_windows(windows, requests, scratch, source=True)
                for peer, windows in self._streams.outgoing.items()
            }
            return
        if self._remembered is not bound:
            self._copy_sources = fused_copies([(self._previous[name].view(-1), shard.view(-1))
                                               for name, shard in _sources(bound)])
            self._remembered = bound
        self._copy_sources()

    def run(self, bind: Callable[[], BoundStreams]) -> DeltaResult:
        """Send what changed, write it into the targets and check them. Collective.

        ``bind`` gives the streams over this sync's shards. If it raises an :class:`AffineTransferExecutionError` on
        any process, or the changes of any process take more than half the bytes of all it sends, nothing is sent.
        """
        self._turn += 1
        try:
            bound = bind()
            changes = self._find(bound)
            failure = _TOO_MANY if changes is None else 0
        except AffineTransferExecutionError:
            # The full transfer that follows refuses the same shards, with the error, on every process.
            failure = _UNUSABLE
        failure = self._agree(torch.tensor([failure], device=self._device))
        if failure:
            return DeltaResult(reason=_REASONS[failure])

        headers = {
            peer: torch.empty(len(windows) + sum(map(_digest_length, windows)), dtype=torch.int64, device=self._device)
            for peer, windows in bound.incoming.items()
        }
        exchange({peer: sent.header for peer, sent in changes.items()}, headers, self._group)
        counts = {peer: headers[peer][:len(windows)].tolist() for peer, windows in bound.incoming.items()}
        positions, values = ({
            peer: torch.empty(sum(per_window), dtype=dtype, device=self._device)
            for peer, per_window in counts.items()
        } for dtype in (_POSITION, self._streams.dtype))
        exchange({peer: sent.positions for peer, sent in changes.items()}, positions, self._group)
        exchange({peer: sent.values for peer, sent in changes.items()}, values, self._group)

        bound.copy_local()
        differs = torch.zeros(1, dtype=torch.int64, device=self._device)
        for peer, windows in bound.incoming.items():
            digests = headers[peer][len(windows):]
            differs |= _write(windows, counts[peer], positions[peer], values[peer], digests, self._turn)
        failure = self._agree(differs * _DIFFERS)
        if not failure:
            self.remember(bound)
        sent = [tensor for peer_changes in changes.values() for tensor in peer_changes]
        received = [*headers.values(), *positions.values(), *values.values()]
        return DeltaResult(changed_elements=sum(sent.values.numel() for sent in changes.values()),
                           sent_bytes=sum(map(_bytes, sent)),
                           received_bytes=sum(map(_bytes, received)),
                           reason=_REASONS[failure])

    def _find(self, bound: BoundStreams) -> Optional[Dict[int, _Changes]]:
        """What to send each peer, or ``None`` if that is more than half the bytes of its streams."""
        streams = [window.packed for windows in bound.outgoing.values() for window in windows]
        room = sum(map(_bytes, streams)) // 2
        changes = {}
        for peer, windows in bound.outgoing.items():
            counts, digests, positions, values = [], [], [], []
            for window, previous in zip(windows, self._previous_windows[peer]):
                now = window.pack()
                changed = (_bits(now) != _bits(previous.pack())).nonzero().view(-1)
                counts.append(changed.numel())
                digests.append(stream_digest(now, self._turn))
                positions.append(changed.to(_POSITION))
                values.append(now[changed])
                room -= _bytes(positions[-1]) + _bytes(values[-1])
                if room < 0:
                    return None
            header = torch.cat([torch.tensor(counts, dtype=torch.int64, device=self._device), *digests])
            changes[peer] = _Changes(header, torch.cat(positions), torch.cat(values))
        return changes

    def _agree(self, failure: torch.Tensor) -> int:
        """The largest ``failure`` of all processes."""
        dist.all_reduce(failure, op=dist.ReduceOp.MAX, group=self._group)
        return int(failure.item())


def _write(windows, counts: List[int], positions: torch.Tensor, values: torch.Tensor, digests: torch.Tensor,
           turn: int) -> torch.Tensor:
    """Write one peer's changes into the target regions, and tell whether any window now differs from its digest."""
    differs = torch.zeros(1, dtype=torch.bool, device=digests.device)
    first = first_digest = 0
    for window, count in zip(windows, counts):
        packed = window.pack()
        if count:
            packed[positions[first:first + count].long()] = values[first:first + count]
            window.unpack()
            # What the target shards hold now, not what was meant for them.
            packed = window.pack()
            first += count
        expected = digests[first_digest:first_digest + _digest_length(window)]
        differs |= (stream_digest(packed, turn) != expected).any()
        first_digest += expected.numel()
    return differs


def _sources(bound: BoundStreams) -> List[Tuple[str, torch.Tensor]]:
    return [(request.key, shard) for request in bound.requests for shard in request.source_buffers.values()]


def _digest_length(window) -> int:
    return digest_length(_bytes(window.packed))


def _bits(stream: torch.Tensor) -> torch.Tensor:
    """The elements as integers, so that equal means equal bits: 0.0 differs from -0.0, and a NaN equals itself."""
    return stream.view(_SAME_SIZE_INT[stream.element_size()])


def _bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()
