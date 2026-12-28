# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""The digest of a region, checked against regions built by hand with ``as_strided``.

The running example is the 4 x 3 column block of a 4 x 6 parameter: in a row-major shard of the whole parameter it
starts at element 1 and its rows stride by 6, and in a column-major shard of the block alone it is (1, 4)-strided.
"""

import pytest
import torch

from deepspeed.checkpoint.affine_digest import region_digest

DTYPES = [torch.bfloat16, torch.float16, torch.float32]
SOURCE = (1, (4, 3), (6, 1))
TARGET = (0, (4, 3), (1, 4))


def _block(buffer, layout):
    offset, shape, strides = layout
    return torch.as_strided(buffer, shape, strides, buffer.storage_offset() + offset)


def _distinct(numel, dtype):
    # Small integers are exact in every dtype here, so no two elements share their bits.
    return torch.arange(numel, dtype=torch.float32).to(dtype)


@pytest.mark.parametrize('dtype', DTYPES)
def test_the_digest_is_equal_for_the_same_values_in_two_layouts(dtype):
    source = _distinct(24, dtype)
    target = torch.empty(12, dtype=dtype)
    _block(target, TARGET).copy_(_block(source, SOURCE))
    assert torch.equal(region_digest(source, *SOURCE), region_digest(target, *TARGET))


@pytest.mark.parametrize('dtype', DTYPES)
def test_the_digest_changes_when_an_element_changes_or_two_trade_places(dtype):
    source = _distinct(24, dtype)
    target = torch.empty(12, dtype=dtype)
    _block(target, TARGET).copy_(_block(source, SOURCE))
    reference = region_digest(target, *TARGET)

    changed = target.clone()
    changed[5] += 100
    assert not torch.equal(region_digest(changed, *TARGET), reference)

    # Same values, so the same sum: only the position weighting can tell the two apart.
    swapped = target.clone()
    swapped[[2, 9]] = swapped[[9, 2]]
    assert not torch.equal(region_digest(swapped, *TARGET), reference)


@pytest.mark.parametrize('dtype', DTYPES)
def test_a_region_of_one_element_may_have_any_stride(dtype):
    source = _distinct(24, dtype)
    assert torch.equal(region_digest(source, 5, (1, ), (6, )), region_digest(source[5:6].clone(), 0, (1, ), (1, )))


def test_the_digest_of_a_large_region_is_exact():
    # More words than are digested at a time, each 0xFFFF, the largest: checked against Python's exact integers.
    words = (1 << 22) + 5
    region = torch.full((words, ), -1, dtype=torch.int16).view(torch.float16)
    total, weighted = region_digest(region, 0, (words, ), (1, )).tolist()
    assert total == 0xFFFF * words
    assert weighted == 0xFFFF * sum(position % 65521 + 1 for position in range(words))
