# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""The digest of a packed stream, checked against its definition in Python's exact integers."""

import pytest
import torch

from deepspeed.checkpoint.affine_digest import digest_length, stream_digest

ROW_BYTES = 4 << 20
WEIGHT_BASE, WEIGHT_PRIME = 0x463e274c, 2**31 - 1


def random_bits(numel, dtype, seed=0):
    size = torch.empty(0, dtype=dtype).element_size()
    raw = torch.randint(0, 256, (numel * size, ), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))
    return raw.view(dtype)


def defined_digest(stream, turn=0):
    raw = bytes(stream.view(torch.uint8).numpy())
    digest = []
    for start in range(0, len(raw), ROW_BYTES):
        row = raw[start:start + ROW_BYTES]
        total, weight = 0, pow(WEIGHT_BASE, turn, WEIGHT_PRIME)
        for at in range(0, len(row), 4):
            total += int.from_bytes(row[at:at + 4].ljust(4, b'\0'), 'little', signed=True) * weight
            weight = weight * WEIGHT_BASE % WEIGHT_PRIME
        # As a signed 64-bit integer.
        digest.append((total + 2**63) % 2**64 - 2**63)
    return digest


# An odd number of 2-byte elements ends in half a word, and the last case ends one element into its second row.
@pytest.mark.parametrize('dtype, numel', [(torch.bfloat16, 1), (torch.bfloat16, 4097), (torch.float32, 1000),
                                          (torch.int8, 7), (torch.float64, 33), (torch.bfloat16, ROW_BYTES // 2 + 1)])
@pytest.mark.parametrize('turn', [0, 1, 12345])
def test_the_digest_is_the_defined_one(dtype, numel, turn):
    stream = random_bits(numel, dtype)

    digest = stream_digest(stream, turn)

    assert digest.tolist() == defined_digest(stream, turn)
    assert digest.numel() == digest_length(numel * stream.element_size())


def test_sums_past_64_bits_wrap():
    # Every word is -2**31, the largest there is, so the sum of one row passes 2**64.
    stream = torch.full((ROW_BYTES // 4, ), -2**31, dtype=torch.int32)

    assert stream_digest(stream).tolist() == defined_digest(stream)


def test_an_empty_stream_has_an_empty_digest():
    assert stream_digest(torch.empty(0, dtype=torch.bfloat16)).numel() == digest_length(0) == 0


def test_a_change_shows_in_its_own_row():
    stream = random_bits(ROW_BYTES // 2 + 50, torch.bfloat16)
    before = stream_digest(stream)
    for element, row in [(0, 0), (12345, 0), (ROW_BYTES // 2 - 1, 0), (ROW_BYTES // 2 + 49, 1)]:
        changed = stream.clone()
        changed.view(torch.int16)[element] ^= 1

        differs = stream_digest(changed) != before

        assert differs.tolist() == [row == 0, row == 1]


def test_two_words_that_trade_places_are_noticed():
    stream = torch.arange(5000, dtype=torch.float32)
    swapped = stream.clone()
    swapped[[7, 4000]] = swapped[[4000, 7]]

    assert not torch.equal(stream_digest(swapped), stream_digest(stream))


def test_a_change_that_cancels_at_one_turn_shows_at_another():
    # The first two weights of turn 0 are 1 and the base.
    stream = torch.arange(1000, dtype=torch.int32)
    changed = stream.clone()
    changed[0] += WEIGHT_BASE
    changed[1] -= 1

    differs = [not torch.equal(stream_digest(changed, turn), stream_digest(stream, turn)) for turn in range(4)]

    assert differs == [False, True, True, True]
