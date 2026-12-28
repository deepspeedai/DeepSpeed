# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""A digest of one strided region of a shard, equal for equal elements in any layout.

A plan segment names one region of a source shard and one of a target shard, with the same ``shape``. Digesting each
in the segment's row-major order lets the two sides compare what they hold without moving the data again.
"""

from typing import Sequence

import torch

# A prime below 2**16: each word (< 2**16) times its weight (<= this) stays below 2**32, so a sum over fewer than
# 2**31 words cannot overflow int64.
_WEIGHT_MODULUS = 65521
# Words converted to int64 at a time, to bound the digest's scratch memory.
_DIGEST_CHUNK = 1 << 22


def region_digest(buffer: torch.Tensor, offset: int, shape: Sequence[int], strides: Sequence[int]) -> torch.Tensor:
    """``[sum, weighted sum]`` (int64) of the region's 16-bit words, in the segment's row-major order.

    Each element counts as the 16-bit words it is stored in (one byte for one-byte types), so equal means equal bits:
    0.0 differs from -0.0. The weighted sum weighs word ``i`` by ``i % 65521 + 1``, so equal values in another order
    give another digest. Two regions with the same elements in the same row-major order give the same digest in any
    layout.
    """
    # Plan offsets count from the shard's first element; as_strided counts from the start of its storage.
    region = torch.as_strided(buffer, tuple(shape), tuple(strides), buffer.storage_offset() + offset)
    word_type = torch.uint8 if region.element_size() == 1 else torch.int16
    # A view as smaller words needs a last dimension of stride 1, which the added one has in any layout.
    words = region.unsqueeze(-1).view(word_type).reshape(-1)
    digest = torch.zeros(2, dtype=torch.int64, device=words.device)
    for start in range(0, words.numel(), _DIGEST_CHUNK):
        # int16 is signed; the mask makes each word its unsigned value.
        chunk = words[start:start + _DIGEST_CHUNK].to(torch.int64) & 0xFFFF
        weights = torch.arange(start, start + chunk.numel(), device=words.device) % _WEIGHT_MODULUS + 1
        digest += torch.stack([chunk.sum(), (chunk * weights).sum()])
    return digest
