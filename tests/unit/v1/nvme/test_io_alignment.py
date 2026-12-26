# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os

import pytest
import torch
import deepspeed
from deepspeed.ops.op_builder import AsyncIOBuilder

if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
    pytest.skip('Skip tests since async-io is not compatible', allow_module_level=True)

BLOCK_SIZE = 1024 * 1024
QUEUE_DEPTH = 2


def _new_handle(intra_op_parallelism=1, block_size=BLOCK_SIZE):
    return AsyncIOBuilder().load().aio_handle(block_size, QUEUE_DEPTH, False, False, intra_op_parallelism)


def _thread_alignment(path):
    """Alignment that each thread's share of a request on `path` needs."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_DIRECT, 0o600)
    try:
        return _new_handle().get_alignment(fd)
    finally:
        os.close(fd)


@pytest.fixture
def io_file(tmp_path):
    path = str(tmp_path / 'aligned.bin')
    alignment = _thread_alignment(path)
    handle = _new_handle()
    data = handle.new_cpu_locked_tensor(4 * alignment, torch.empty(0, dtype=torch.uint8))
    try:
        data.copy_(torch.randint(0, 255, (data.numel(), ), dtype=torch.uint8))
        assert handle.sync_pwrite(data, path) != -1
    finally:
        handle.free_cpu_locked_tensor(data)
    return path, alignment


class _LockedTensor:

    def __init__(self, handle, num_bytes):
        self.handle = handle
        self.tensor = handle.new_cpu_locked_tensor(num_bytes, torch.empty(0, dtype=torch.uint8))

    def __enter__(self):
        return self.tensor

    def __exit__(self, *exc):
        self.handle.free_cpu_locked_tensor(self.tensor)


@pytest.mark.parametrize('intra_op_parallelism', [1, 2])
def test_get_alignment_of_fd(tmp_path, intra_op_parallelism):
    handle = _new_handle(intra_op_parallelism)
    path = str(tmp_path / 'alignment.bin')

    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_DIRECT, 0o600)
    try:
        alignment = handle.get_alignment(fd)
    finally:
        os.close(fd)
    per_thread = alignment // intra_op_parallelism
    assert alignment == intra_op_parallelism * per_thread
    assert per_thread >= 512 and per_thread & (per_thread - 1) == 0
    assert alignment >= handle.get_alignment()

    fd = os.open(path, os.O_RDWR)
    try:
        assert handle.get_alignment(fd) == handle.get_alignment()
    finally:
        os.close(fd)


@pytest.mark.parametrize('read_op', [True, False], ids=['read', 'write'])
@pytest.mark.parametrize('async_op', [False, True], ids=['sync', 'async'])
def test_misaligned_file_offset_is_rejected(io_file, read_op, async_op):
    path, alignment = io_file
    handle = _new_handle()
    with _LockedTensor(handle, alignment) as buffer:
        op = handle.pread if read_op else handle.pwrite
        assert op(buffer, path, False, async_op, alignment // 2) == -1
        assert op(buffer, path, False, async_op, alignment) != -1
        if async_op:
            # The rejected request was never scheduled.
            assert handle.wait() == 1


@pytest.mark.parametrize('read_op', [True, False], ids=['read', 'write'])
def test_misaligned_thread_share_is_rejected(io_file, read_op):
    path, alignment = io_file
    handle = _new_handle(intra_op_parallelism=2)
    op = handle.sync_pread if read_op else handle.sync_pwrite
    with _LockedTensor(handle, 2 * alignment) as buffer:
        assert op(buffer, path) != -1
    # Each of the two threads would transfer 1.5 alignment units.
    with _LockedTensor(handle, 3 * alignment) as buffer:
        assert op(buffer, path) == -1


def test_misaligned_block_size_is_rejected(io_file):
    path, alignment = io_file
    handle = _new_handle(block_size=alignment + alignment // 2)
    with _LockedTensor(handle, 2 * alignment) as buffer:
        assert handle.sync_pread(buffer, path) == -1
    # A request that fits in one block is a single aligned transfer.
    with _LockedTensor(handle, alignment) as buffer:
        assert handle.sync_pread(buffer, path) != -1


def test_misaligned_fd_write_is_rejected_and_fd_kept(io_file):
    path, alignment = io_file
    handle = _new_handle()
    fd = os.open(path, os.O_WRONLY | os.O_DIRECT)
    try:
        with _LockedTensor(handle, alignment) as buffer:
            assert handle.async_pwrite(buffer, fd, alignment // 2) == -1
            os.fstat(fd)
            assert handle.async_pwrite(buffer, fd, alignment) != -1
            assert handle.wait() == 1
    finally:
        os.close(fd)


def test_misaligned_buffer_is_rejected_by_unbounced_write(tmp_path):
    handle = _new_handle()
    path = str(tmp_path / 'unbounced.bin')
    alignment = _thread_alignment(path)
    with _LockedTensor(handle, alignment + 1) as buffer:
        assert handle.write(buffer[:alignment], path, False) != -1
        # write() transfers the buffer itself, so a view one byte in cannot use O_DIRECT.
        assert handle.write(buffer[1:], path, False) == -1
