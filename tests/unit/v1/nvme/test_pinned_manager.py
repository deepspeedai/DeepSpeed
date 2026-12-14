# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import subprocess
import sys
import textwrap

import pytest
import torch
import deepspeed
from deepspeed.ops.op_builder import AsyncIOBuilder

if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
    pytest.skip('Skip tests since async-io is not compatible', allow_module_level=True)

BLOCK_SIZE = 1024
QUEUE_DEPTH = 2
IO_PARALLEL = 1
NUM_ELEMS = 4 * BLOCK_SIZE


def _new_handle():
    return AsyncIOBuilder().load().aio_handle(BLOCK_SIZE, QUEUE_DEPTH, False, False, IO_PARALLEL)


def test_narrow_of_locked_buffer_is_pinned():
    handle = _new_handle()
    buffer = handle.new_cpu_locked_tensor(NUM_ELEMS, torch.empty(0, dtype=torch.float))
    try:
        assert handle.is_pinned(buffer)
        # A slice/view falls inside the locked range, so range-based recognition
        # must report it as pinned too (exact-base matching would miss it).
        assert handle.is_pinned(buffer.narrow(0, BLOCK_SIZE, BLOCK_SIZE))
    finally:
        handle.free_cpu_locked_tensor(buffer)


def test_buffer_is_shared_across_handles():
    handle_a = _new_handle()
    handle_b = _new_handle()
    buffer = handle_a.new_cpu_locked_tensor(NUM_ELEMS, torch.empty(0, dtype=torch.float))
    try:
        # The pinned-tensor manager is process-wide, so a buffer locked through one
        # handle must be recognized by any other handle.
        assert handle_b.is_pinned(buffer)
    finally:
        handle_a.free_cpu_locked_tensor(buffer)


def test_unmanaged_buffer_is_not_pinned():
    handle = _new_handle()
    assert not handle.is_pinned(torch.empty(NUM_ELEMS, dtype=torch.float))


def test_pin_handle_buffer_recognized_by_aio_handle():
    # Buffers allocated via the standalone pin_memory op must share the same
    # process-wide manager as async_io, so aio_handle.is_pinned sees them.
    from deepspeed.ops.op_builder import PinMemoryBuilder
    if not deepspeed.ops.__compatible_ops__.get(PinMemoryBuilder.NAME, True):
        pytest.skip('Skip tests since pin_memory is not compatible')

    pin_handle = PinMemoryBuilder().load().pin_handle()
    aio_handle = _new_handle()
    buffer = pin_handle.new_cpu_locked_tensor(NUM_ELEMS, torch.empty(0, dtype=torch.float))
    try:
        assert pin_handle.is_pinned(buffer)
        assert aio_handle.is_pinned(buffer)
        assert aio_handle.is_pinned(buffer.narrow(0, BLOCK_SIZE, BLOCK_SIZE))
    finally:
        pin_handle.free_cpu_locked_tensor(buffer)


@pytest.mark.parametrize('lock', ['none', 'best_effort', 'required'])
def test_io_tensor_lock_modes(lock):
    handle = _new_handle()
    buffer = handle.new_cpu_io_tensor(NUM_ELEMS, torch.empty(0, dtype=torch.float), lock=lock)
    try:
        assert buffer.numel() == NUM_ELEMS and buffer.dtype == torch.float
        assert buffer.data_ptr() % os.sysconf('SC_PAGESIZE') == 0
        # Only page-locked buffers count as pinned, so ZeRO's swap pools keep rejecting unlocked ones.
        assert handle.is_pinned(buffer) == (lock != 'none')
    finally:
        assert handle.free_cpu_io_tensor(buffer)


@pytest.mark.parametrize('huge_pages', ['on', 'off'])
def test_io_tensor_huge_pages(huge_pages):
    handle = _new_handle()
    buffer = handle.new_cpu_io_tensor(NUM_ELEMS,
                                      torch.empty(0, dtype=torch.uint8),
                                      huge_pages=huge_pages,
                                      populate=True)
    try:
        if huge_pages == 'on':
            assert buffer.data_ptr() % (2 << 20) == 0
        assert not handle.is_pinned(buffer)
    finally:
        handle.free_cpu_io_tensor(buffer)


def test_io_tensor_rejects_unknown_modes():
    handle = _new_handle()
    with pytest.raises(RuntimeError, match='lock must be'):
        handle.new_cpu_io_tensor(NUM_ELEMS, torch.empty(0, dtype=torch.float), lock='always')
    with pytest.raises(RuntimeError, match='huge_pages must be'):
        handle.new_cpu_io_tensor(NUM_ELEMS, torch.empty(0, dtype=torch.float), huge_pages='yes')


@pytest.mark.parametrize('lock', ['none', 'required'])
def test_io_tensor_round_trip(tmp_path, lock):
    handle = _new_handle()
    example = torch.empty(0, dtype=torch.uint8)
    source = handle.new_cpu_io_tensor(NUM_ELEMS, example, lock=lock)
    target = handle.new_cpu_io_tensor(NUM_ELEMS, example, lock=lock)
    try:
        source.copy_(torch.randint(0, 255, (NUM_ELEMS, ), dtype=torch.uint8))
        path = str(tmp_path / 'io_tensor.bin')
        assert handle.sync_pwrite(source, path) != -1
        assert handle.sync_pread(target, path) != -1
        assert torch.equal(source, target)
    finally:
        handle.free_cpu_io_tensor(source)
        handle.free_cpu_io_tensor(target)


def test_misaligned_view_of_io_tensor_round_trip(tmp_path):
    handle = _new_handle()
    example = torch.empty(0, dtype=torch.uint8)
    buffer = handle.new_cpu_io_tensor(NUM_ELEMS + 1, example)
    try:
        # A view one byte in is not aligned for O_DIRECT, so DeepNVMe must copy it through a bounce buffer.
        view = buffer[1:]
        view.copy_(torch.randint(0, 255, (NUM_ELEMS, ), dtype=torch.uint8))
        path = str(tmp_path / 'io_tensor.bin')
        assert handle.sync_pwrite(view, path) != -1
        expected = view.clone()
        view.zero_()
        assert handle.sync_pread(view, path) != -1
        assert torch.equal(view, expected)
    finally:
        handle.free_cpu_io_tensor(buffer)


@pytest.mark.skipif(os.geteuid() == 0, reason='root ignores RLIMIT_MEMLOCK')
def test_lock_modes_under_memlock_limit():
    # Run in a child process: lowering RLIMIT_MEMLOCK cannot be undone without privileges.
    script = textwrap.dedent(f'''
        import resource
        import torch
        from deepspeed.ops.op_builder import AsyncIOBuilder
        handle = AsyncIOBuilder().load().aio_handle({BLOCK_SIZE}, {QUEUE_DEPTH}, False, False, {IO_PARALLEL})
        _, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (0, hard))
        example = torch.empty(0, dtype=torch.uint8)
        buffer = handle.new_cpu_io_tensor(1 << 20, example, lock='best_effort')
        assert not handle.is_pinned(buffer)
        handle.free_cpu_io_tensor(buffer)
        for allocate in (lambda: handle.new_cpu_io_tensor(1 << 20, example, lock='required'),
                         lambda: handle.new_cpu_locked_tensor(1 << 20, example)):
            try:
                allocate()
            except RuntimeError as e:
                assert 'page-locked' in str(e)
            else:
                raise AssertionError('expected the locked allocation to fail')
        print('ok')
    ''')
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().endswith('ok'), result.stdout + result.stderr


def test_aio_handle_buffer_recognized_by_pin_handle():
    from deepspeed.ops.op_builder import PinMemoryBuilder
    if not deepspeed.ops.__compatible_ops__.get(PinMemoryBuilder.NAME, True):
        pytest.skip('Skip tests since pin_memory is not compatible')

    pin_handle = PinMemoryBuilder().load().pin_handle()
    aio_handle = _new_handle()
    buffer = aio_handle.new_cpu_locked_tensor(NUM_ELEMS, torch.empty(0, dtype=torch.float))
    try:
        assert aio_handle.is_pinned(buffer)
        assert pin_handle.is_pinned(buffer)
    finally:
        aio_handle.free_cpu_locked_tensor(buffer)
