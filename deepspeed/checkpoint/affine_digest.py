# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""A digest of a packed stream of elements, for two ends of a transfer to compare what they hold.

Both ends pack the same regions in the same order (:mod:`~deepspeed.checkpoint.affine_streams`), so equal elements give
equal streams whatever the layouts of the two shards are, and a few integers per window tell whether they are equal.
"""

import functools

import torch

__all__ = ['digest_length', 'stream_digest']

# Words of 32 bits that share one digest value, and rows digested at a time, to bound the scratch memory (32 MiB).
_ROW_WORDS = 1 << 20
_ROW_BYTES = 4 * _ROW_WORDS
_ROWS_AT_ONCE = 4
# The weights are the powers of a primitive root of the prime 2**31 - 1, drawn at random. So no two words of a row have
# the same weight, and every platform computes the same ones.
_WEIGHT_PRIME = (1 << 31) - 1
_WEIGHT_BASE = 0x463e274c


# Two turns, for the two checks of one sync.
@functools.lru_cache(maxsize=2)
def _weights(device: torch.device, turn: int) -> torch.Tensor:
    weights = torch.full((1, ), pow(_WEIGHT_BASE, turn, _WEIGHT_PRIME), dtype=torch.int64, device=device)
    while weights.numel() < _ROW_WORDS:
        weights = torch.cat([weights, weights * pow(_WEIGHT_BASE, weights.numel(), _WEIGHT_PRIME) % _WEIGHT_PRIME])
    return weights


def digest_length(stream_bytes: int) -> int:
    """How many integers :func:`stream_digest` gives for a stream of ``stream_bytes``."""
    return -(-stream_bytes // _ROW_BYTES)


def stream_digest(stream: torch.Tensor, turn: int = 0) -> torch.Tensor:
    """One int64 for every started 4 MiB of ``stream``, a contiguous tensor at the start of its storage.

    Each is the sum modulo ``2**64`` of the 32-bit words of its 4 MiB, as signed integers, times fixed 31-bit weights.
    It is certain to change when one word of the 4 MiB does, and when two different words trade places, since such a
    difference is a nonzero integer below ``2**64``. Other changes would have to cancel in that sum. Equal means equal
    bits: 0.0 differs from -0.0.

    ``turn`` picks the weights, which are other ones at every turn, with the same properties. So a change that cancels
    at one turn should not at the next, and a repeated check that takes the turns one by one does not keep missing it.
    """
    raw = stream.view(-1).view(torch.uint8)
    weights = _weights(stream.device, turn)
    whole = raw.numel() // _ROW_BYTES * _ROW_BYTES
    digest = [torch.empty(0, dtype=torch.int64, device=stream.device)]
    for rows in raw[:whole].view(torch.int32).view(-1, _ROW_WORDS).split(_ROWS_AT_ONCE):
        digest.append((rows * weights).sum(dim=1))
    if whole < raw.numel():
        rest = torch.nn.functional.pad(raw[whole:], (0, -raw.numel() % 4)).view(torch.int32)
        digest.append((rest * weights[:rest.numel()]).sum().view(1))
    return torch.cat(digest)
