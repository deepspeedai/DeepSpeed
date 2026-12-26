# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""DeepNVMe does I/O on pageable CPU buffers directly: no bounce buffer when they are contiguous and aligned."""

import os
import time

import pytest
import torch

import deepspeed
from deepspeed.ops.op_builder import AsyncIOBuilder

PAGE = 4096
PAR = 2
NBYTES = 4 << 20  # a multiple of PAR * PAGE


def _handle():
    if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
        pytest.skip("async_io is not compatible with this environment")
    return AsyncIOBuilder().load().aio_handle(1 << 20, 8, False, True, PAR)


def _pageable(nbytes, offset=0):
    """A pageable uint8 tensor of ``nbytes`` whose address is ``offset`` bytes past a page boundary."""
    base = torch.zeros(nbytes + 2 * PAGE, dtype=torch.uint8)
    start = (-base.data_ptr()) % PAGE + offset
    out = base.narrow(0, start, nbytes)
    assert not out.is_pinned() and out.data_ptr() % PAGE == offset % PAGE
    return out


def _file(tmp_path, name="data.bin", nbytes=NBYTES):
    path = str(tmp_path / name)
    data = torch.randint(0, 256, (nbytes, ), dtype=torch.uint8)
    with open(path, "wb") as f:
        f.write(data.numpy().tobytes())
    return path, data


def _filled_before_wait(handle, buffer, path, expected, seconds=20):
    """Submits a read and reports whether the data arrives in ``buffer`` before ``wait()``, which is only so when the
    kernel reads into the buffer itself rather than into a bounce buffer that is copied out at ``wait()``."""
    assert handle.async_pread(buffer, path, 0) == 0
    arrived = False
    deadline = time.time() + seconds
    while time.time() < deadline and not arrived:
        arrived = torch.equal(buffer, expected)
        time.sleep(0.01)
    assert handle.wait() == 1
    return arrived


def test_pageable_aligned_reads_land_in_the_buffer_without_a_bounce_buffer(tmp_path):
    handle = _handle()
    path, data = _file(tmp_path)
    buffer = _pageable(NBYTES)
    assert _filled_before_wait(handle, buffer, path, data)
    assert torch.equal(buffer, data)


@pytest.mark.parametrize("offset", [1, 64, 513])
def test_pageable_misaligned_reads_are_correct(tmp_path, offset):
    handle = _handle()
    path, data = _file(tmp_path)
    buffer = _pageable(NBYTES, offset)
    assert handle.sync_pread(buffer, path, 0) == 1
    assert torch.equal(buffer, data)


def test_pageable_non_contiguous_reads_are_correct(tmp_path):
    handle = _handle()
    path, data = _file(tmp_path)
    wide = torch.zeros((NBYTES // 2, 2), dtype=torch.uint8)
    view = wide[:, 0]
    assert not view.is_contiguous()
    assert handle.sync_pread(view, path, 0) == 1
    assert torch.equal(view, data[:NBYTES // 2])


@pytest.mark.parametrize("offset", [0, 64])
def test_pageable_writes_are_correct(tmp_path, offset):
    handle = _handle()
    data = torch.randint(0, 256, (NBYTES, ), dtype=torch.uint8)
    buffer = _pageable(NBYTES, offset)
    buffer.copy_(data)
    path = str(tmp_path / "out.bin")
    assert handle.async_pwrite(buffer, path, 0) == 0
    assert handle.wait() == 1
    with open(path, "rb") as f:
        assert f.read() == data.numpy().tobytes()


def test_pageable_reads_at_a_file_offset(tmp_path):
    handle = _handle()
    path, data = _file(tmp_path, nbytes=2 * NBYTES)
    buffer = _pageable(NBYTES)
    assert handle.sync_pread(buffer, path, NBYTES) == 1
    assert torch.equal(buffer, data[NBYTES:])


def test_many_pageable_reads_in_flight_on_one_handle(tmp_path):
    handle = _handle()
    path, data = _file(tmp_path, nbytes=8 * PAGE * PAR)
    pieces = [_pageable(PAGE * PAR) for _ in range(8)]
    for i, piece in enumerate(pieces):
        assert handle.async_pread(piece, path, i * PAGE * PAR) == 0
    assert handle.wait() == 8
    for i, piece in enumerate(pieces):
        assert torch.equal(piece, data[i * PAGE * PAR:(i + 1) * PAGE * PAR])


def test_pageable_reads_are_unchanged_by_a_forked_child(tmp_path):
    """A child that forks while no I/O is in flight does not disturb later reads into the parent's buffers."""
    handle = _handle()
    path, data = _file(tmp_path)
    buffer = _pageable(NBYTES)
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    assert handle.sync_pread(buffer, path, 0) == 1
    assert torch.equal(buffer, data)
