# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""``torch.save`` of an object with one large tensor, byte-identical to ``torch.save``, with the data copied and checksummed
by several threads.

``torch.save`` spends most of its time in miniz's single-threaded CRC32 of each tensor record (about 2.4 GB/s) and copies the
tensor through a Python ``write``. Here the zip structure and pickle come from ``torch.save`` under
``torch.serialization.skip_data()``, which writes every tensor record's header but leaves the data region a hole with CRC 0.
The data is then copied into the hole and checksummed in chunks over a thread pool (``zlib.crc32`` and numpy copies release
the GIL), the chunk checksums are combined, and the three places that depend on the checksum are patched: the record's data descriptor, its central-directory entry, and ``.data/serialization_id`` (which ``torch`` derives from the records' CRCs, with its own
CRC in a descriptor and a central-directory entry).

Nothing here is guessed at run time: ``selfcheck`` serializes a small object both ways and compares the bytes, and callers use
this only when it passes, so a ``torch`` whose zip writer works differently falls back to ``torch.save``.
"""

import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from deepspeed.io.zip_plan import central_directory, hash_combine, ID_RECORD, SeekSink, crc32_combine


def _put_crc(buf, offset, crc):
    buf[offset:offset + 4] = np.frombuffer(struct.pack("<I", crc), np.uint8)


def _get_crc(buf, offset):
    return struct.unpack("<I", bytes(buf[offset:offset + 4]))[0]


_PIECE = 64 << 20


def _pieces(source, size):
    """Cover ``[0, size)`` of the tensor record in order: ``(start, array)`` copies and ``(start, length)`` zero runs, each at
    most ``_PIECE`` bytes so a thread pool can share them out."""
    segments = [(0, source)] if isinstance(source, np.ndarray) else sorted(source, key=lambda seg: seg[0])
    out, pos = [], 0
    for start, arr in segments:
        if start < pos or start + arr.size > size:
            raise ValueError("source segments overlap or run past the tensor record")
        for a in range(pos, start, _PIECE):
            out.append((a, min(_PIECE, start - a)))
        for a in range(0, arr.size, _PIECE):
            out.append((start + a, arr[a:a + _PIECE]))
        pos = start + arr.size
    for a in range(pos, size, _PIECE):
        out.append((a, min(_PIECE, size - a)))
    return out


def save(obj, out, source, threads=8, size=None):
    """Serialize ``obj`` into the uint8 buffer ``out`` as ``torch.save`` would and return the byte count.

    ``source`` holds the bytes of the one tensor storage in ``obj`` (the whole storage, which is what ``torch.save``
    writes): a uint8 array, or a list of ``(offset, uint8 array)`` segments of a storage of ``size`` bytes whose gaps are
    zero. The storage of the tensor in ``obj`` itself is not read. Raises ``ValueError`` if the layout is not the expected
    one: the caller then uses ``torch.save``."""
    size = len(source) if size is None else size
    sink = SeekSink(out)
    with torch.serialization.skip_data():
        torch.save(obj, sink)
    n = sink.end
    recs = central_directory(out, n)
    data_recs = [r for r in recs if "/data/" in r[0]]
    if len(data_recs) != 1 or data_recs[0][3] != size:
        raise ValueError("expected exactly one tensor record the size of the source")
    name, central_crc, data, _, desc_crc = data_recs[0]
    if data + size > n:
        raise ValueError("unexpected zip layout")

    def one(piece):
        a, src = piece
        if isinstance(src, int):
            out[data + a:data + a + src] = 0
            length = src
        else:
            length = src.size
            out[data + a:data + a + length] = src
        return zlib.crc32(memoryview(out[data + a:data + a + length])), length

    pieces = _pieces(source, size)
    with ThreadPoolExecutor(max(1, min(threads, len(pieces)))) as pool:
        parts = list(pool.map(one, pieces))
    crc = 0
    for c, length in parts:
        crc = crc32_combine(crc, c, length)
    _put_crc(out, central_crc, crc)
    _put_crc(out, desc_crc, crc)

    ids = [r for r in recs if r[0].endswith(ID_RECORD)]
    if ids:
        id_name, id_central_crc, id_data, id_size, id_desc_crc = ids[0]
        combined = 0
        for rec_name, rec_central_crc, _, rec_size, _ in recs:
            if rec_name == id_name or rec_size == 0:  # torch leaves empty records out of the hash
                continue
            combined = hash_combine(combined, crc if rec_name == name else _get_crc(out, rec_central_crc))
        old = bytes(out[id_data:id_data + id_size]).decode()
        new = (old[:20] + str(combined).zfill(20)).encode()
        if len(new) != id_size:
            raise ValueError("unexpected serialization id")
        out[id_data:id_data + id_size] = np.frombuffer(new, np.uint8)
        id_crc = zlib.crc32(new)
        _put_crc(out, id_central_crc, id_crc)
        _put_crc(out, id_desc_crc, id_crc)
    return n


def selfcheck(threads=4):
    """True if this ``torch`` writes zip files the way ``save`` assumes: a small object comes out byte-identical, given as one
    array and as shifted segments with a zero gap (the way 2.6 hands over fragments staged at unaligned offsets)."""
    try:
        storage = torch.zeros(300001 + 1000, dtype=torch.float32)
        storage[:300001] = torch.arange(300001, dtype=torch.float32) % 977
        obj = {"param": storage[:300001].view(-1, 1), "cat_dim": 0}
        a = np.zeros(4 << 20, np.uint8)
        sink = SeekSink(a)
        torch.save(obj, sink)
        raw = storage.view(torch.uint8).numpy()
        b = np.zeros(4 << 20, np.uint8)
        n = save(obj, b, raw, threads)
        staged = np.zeros(raw.size + 7, np.uint8)
        staged[7:] = raw
        cut = 3 * 4 * 33333 + 4
        segments = [(0, staged[7:7 + cut]), (cut, staged[7 + cut:7 + 300001 * 4])]
        c = np.full(4 << 20, 0xAB, np.uint8)
        m = save(obj, c, segments, threads, size=raw.size)
        return n == m == sink.end and bytes(a[:n]) == bytes(b[:n]) == bytes(c[:n])
    except Exception:  # noqa: BLE001 - any failure means: use torch.save
        return False
