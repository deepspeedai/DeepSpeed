# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Raw fragment files with O_DIRECT I/O for the universal checkpoint converter's large temporary fragments.

A raw fragment is a 4096-byte header (``MAGIC``, then JSON ``{"dtype", "numel"}``, NUL padded) followed by the tensor's
bytes. The converter writes and reads these temporary files itself, so the format is private to one conversion. Reads
and writes go through O_DIRECT in large blocks when the filesystem allows it and fall back to buffered I/O otherwise.
"""

import errno
import json
import mmap
import os

import torch

BLOCK = 4096
CHUNK = 8 * 1024 * 1024
MAGIC = b"DSRAWFRAG1\n"
_ENV = "DS_UC_DIRECT_IO"


def enabled():
    return os.environ.get(_ENV, "1") != "0"


def alloc_aligned(nbytes):
    """Anonymous page-aligned buffer, asking for transparent huge pages where the kernel offers them."""
    buf = mmap.mmap(-1, max(nbytes, BLOCK), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        buf.madvise(mmap.MADV_HUGEPAGE)
    except (AttributeError, OSError):
        pass
    return buf


def _round_up(n):
    return -(-n // BLOCK) * BLOCK


def _open_direct(path, flags):
    try:
        return os.open(path, flags | os.O_DIRECT, 0o644), True
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
        return os.open(path, flags, 0o644), False


_stage = None


def write_fragment(path, src):
    """Write the 1-D tensor ``src`` to ``path`` as a raw fragment. Returns False if ``src`` cannot be written raw."""
    global _stage
    if src.dtype != torch.float32 or src.dim() != 1:
        return False
    nbytes = src.numel() * 4
    total = BLOCK + _round_up(nbytes)
    if _stage is None or len(_stage) < total:
        _stage = alloc_aligned(total)
    header = MAGIC + json.dumps({"dtype": "float32", "numel": src.numel()}).encode()
    _stage[:BLOCK] = header + b"\0" * (BLOCK - len(header))
    if nbytes:
        torch.frombuffer(memoryview(_stage)[BLOCK:BLOCK + nbytes], dtype=torch.float32).copy_(src)
    if nbytes % BLOCK:
        _stage[BLOCK + nbytes:total] = b"\0" * (total - BLOCK - nbytes)
    fd, direct = _open_direct(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    try:
        view = memoryview(_stage)
        for off in range(0, total, CHUNK):
            end = min(off + CHUNK, total)
            n = os.pwrite(fd, view[off:end], off)
            if n != end - off:
                raise OSError(f"short write to {path}: {n} of {end - off} bytes at {off}")
        os.ftruncate(fd, BLOCK + nbytes)
    finally:
        os.close(fd)
    return True


_out_stage = None
OUT_CHUNK = 64 * 1024 * 1024


def direct_output_enabled():
    return enabled() and os.environ.get("DS_UC_DIRECT_OUT", "1") != "0"


class DirectWriter:
    """File-like sink for ``torch.save`` that writes the file with O_DIRECT in 64 MB blocks through a reused aligned
    staging buffer, so a large output does not pass through the page cache. ``close()`` pads and trims the last block."""

    def __init__(self, path):
        global _out_stage
        if _out_stage is None:
            _out_stage = alloc_aligned(OUT_CHUNK)
        self._buf = _out_stage
        self._view = memoryview(_out_stage)
        self._fd, self._direct = _open_direct(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        self._n = 0
        self._off = 0

    def write(self, data):
        src = memoryview(data).cast("B")
        length, pos = len(src), 0
        while pos < length:
            take = min(OUT_CHUNK - self._n, length - pos)
            self._view[self._n:self._n + take] = src[pos:pos + take]
            self._n += take
            pos += take
            if self._n == OUT_CHUNK:
                self._flush_block(OUT_CHUNK)
        return length

    def _flush_block(self, size):
        n = os.pwrite(self._fd, self._view[:size], self._off)
        if n != size:
            raise OSError(f"short write: {n} of {size} bytes at {self._off}")
        self._off += size
        self._n = 0

    def tell(self):
        return self._off + self._n

    def flush(self):
        pass

    def close(self):
        total = self._off + self._n
        try:
            if self._n:
                padded = _round_up(self._n)
                self._view[self._n:padded] = b"\0" * (padded - self._n)
                n = os.pwrite(self._fd, self._view[:padded], self._off)
                if n != padded:
                    raise OSError(f"short write: {n} of {padded} bytes at {self._off}")
            os.ftruncate(self._fd, total)
        finally:
            os.close(self._fd)


POINTER_MAGIC = b"DSRAWPTR1\n"


def write_pointer(path, shard, offset, numel):
    """Write a pointer file: a raw float32 fragment that stays in ``shard`` at byte ``offset`` instead of being copied.

    The consolidation stage reads the data from the shard itself, so the converter never writes or re-reads the fragment.
    A pointer file is always smaller than ``BLOCK`` bytes, which tells it from a raw fragment without opening it."""
    body = POINTER_MAGIC + json.dumps({
        "dtype": "float32",
        "numel": numel,
        "shard": os.path.realpath(shard),
        "offset": offset
    }).encode()
    assert len(body) < BLOCK
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, body)
    finally:
        os.close(fd)


def read_info(path):
    """Description of a raw float32 fragment or pointer file as a dict (``numel``, and ``shard`` and ``offset`` for a
    pointer), or None if ``path`` is some other file."""
    with open(path, "rb", buffering=0) as f:
        head = f.read(BLOCK)
    if head.startswith(MAGIC):
        info = json.loads(head[len(MAGIC):].split(b"\0", 1)[0])
    elif head.startswith(POINTER_MAGIC):
        info = json.loads(head[len(POINTER_MAGIC):])
        if "shard" not in info or "offset" not in info:
            return None
    else:
        return None
    if info.get("dtype") != "float32":
        return None
    return info


def read_header(path):
    """Return the element count of a raw float32 fragment or pointer file, or None if ``path`` is some other file."""
    info = read_info(path)
    return None if info is None else info["numel"]


def read_into(path, dst, offset, numel):
    """Read the ``numel`` float32 values of raw fragment ``path`` into ``dst[offset:offset + 4 * numel]``.

    ``dst`` is a writable bytes-like object whose address is page aligned (from ``alloc_aligned``). The aligned part of
    the read uses O_DIRECT when ``offset`` is a multiple of the block size; the rest is read buffered.
    """
    nbytes = numel * 4
    view = memoryview(dst)
    if os.path.getsize(path) < BLOCK:  # a pointer file: the data is in the shard, at an arbitrary offset
        info = read_info(path)
        if info is None or "shard" not in info or info["numel"] < numel:
            raise OSError(f"{path} is not a fragment or pointer file with {numel} values")
        fd = os.open(info["shard"], os.O_RDONLY)
        try:
            done = 0
            while done < nbytes:
                n = os.preadv(fd, [view[offset + done:offset + nbytes]], info["offset"] + done)
                if n <= 0:
                    raise OSError(f"short read from {info['shard']} at {info['offset'] + done}")
                done += n
        finally:
            os.close(fd)
        return
    direct_bytes = (nbytes // BLOCK) * BLOCK if offset % BLOCK == 0 else 0
    done = 0
    fd, direct = _open_direct(path, os.O_RDONLY) if direct_bytes else (os.open(path, os.O_RDONLY), False)
    try:
        if direct_bytes:
            while done < direct_bytes:
                end = min(done + CHUNK, direct_bytes)
                n = os.preadv(fd, [view[offset + done:offset + end]], BLOCK + done)
                if n != end - done:
                    raise OSError(f"short read from {path}: {n} of {end - done} bytes at {BLOCK + done}")
                done = end
    finally:
        os.close(fd)
    if done < nbytes:
        fd = os.open(path, os.O_RDONLY)
        try:
            while done < nbytes:
                n = os.preadv(fd, [view[offset + done:offset + nbytes]], BLOCK + done)
                if n <= 0:
                    raise OSError(f"short read from {path} at {BLOCK + done}")
                done += n
        finally:
            os.close(fd)
