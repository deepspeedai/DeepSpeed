# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Digests of sharded training state that are the same in every layout.

A parameter's digest is defined on the whole parameter, as if one process held it. Number its 16-bit words in row-major
order and read each as a signed integer ``x[i]``. The digest is two numbers modulo the prime ``p = 2**61 - 1``::

    total = sum of x[i]
    keyed = sum of x[i] * BASE**i

No rank needs the whole parameter to compute it. Both are sums, so every rank adds up the words it holds, at their
places in the whole parameter, and the parts add up to the same digest however the parameter is split. The powers fit
affine maps: the words of an :class:`~deepspeed.checkpoint.affine.AffinePiece` sit at ``offset + sum(stride * index)``,
so their weights are a product of one power per axis, and a rank's part is a few dot products with short vectors.

What the digest is certain to notice, since ``p`` is prime and the powers of ``BASE`` repeat only after ``p - 1``:

- a change to one word, however small;
- two different words changing places;
- the same difference in every word of a box of the parameter.

Any other change goes unnoticed only if ``BASE`` is a root of the nonzero polynomial whose coefficients are the
differences of the parameter's ``n`` words. It has at most ``n - 1`` roots, and ``BASE`` was drawn at random from more
than ``2**57`` primitive roots, so a change that doesn't depend on that draw is missed with a probability below
``n / 2**57``.

The digest sees state, not arithmetic: a wrong update that every holder stores alike has a digest like any other.
"""

import itertools
import math
from typing import Dict, FrozenSet, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import torch

from .affine import AffinePiece, ParamAffineMap

__all__ = ['BASE', 'MODULUS', 'Digest', 'Disagreement', 'LocalPart', 'StateDigester', 'StateDigests', 'locate_change']

MODULUS = (1 << 61) - 1
# Drawn at random among the primitive roots of MODULUS, so its powers only repeat after MODULUS - 1 words. Digests
# compare only when they were made with the same base.
BASE = 0x128faa02f9f261dc

_LOW_BITS = 31
_LOW_MASK = (1 << _LOW_BITS) - 1
# Words of one dot product. A word is at most 2**15 in size. In float64 a weight is split into parts below 2**21, so a
# sum of this many products stays below 2**53 and is exact. In int64 it is split into halves below 2**31.
_BLOCK_WORDS = 1 << 16
_PART_STARTS = (0, 21, 41)
# Words widened to eight bytes at a time, to bound the scratch memory.
_CHUNK_WORDS = 1 << 22
# In LocalPart.copies, for elements this rank doesn't hold: below every digest and every digest with its sign changed.
_NOT_HELD = -MODULUS


class Digest(NamedTuple):
    """The digest of one whole parameter: the sum of its words, and their sum weighted by position."""
    total: int
    keyed: int


class Disagreement(NamedTuple):
    """Ranks whose copies of some elements of a parameter differ, and the digest it has with each one's copy."""
    name: str
    by_rank: Dict[int, Digest]


class LocalPart(NamedTuple):
    """One rank's part of the digests of all parameters, in int64 tensors of the same shape on every rank.

    The ranks add up ``sums`` and take the elementwise maximum of ``copies``, so two all-reduces are all they exchange.
    ``sums`` has one row per parameter, and ``copies`` one per set of ranks that hold the same elements.
    """
    sums: torch.Tensor
    copies: torch.Tensor


class StateDigests(NamedTuple):
    """The digest of every parameter whose holders agree, and the rows of ``copies`` on which holders differ."""
    digests: Dict[str, Digest]
    differing: List[int]


def _fold(value):
    # 2**61 is 1 modulo MODULUS, so the bits above it add to the ones below.
    return (value & MODULUS) + (value >> 61)


def _multiply(left, right):
    """``left * right`` modulo MODULUS, elementwise, for int64 tensors in ``[0, MODULUS)``."""
    left_high, left_low = left >> _LOW_BITS, left & _LOW_MASK
    right_high, right_low = right >> _LOW_BITS, right & _LOW_MASK
    middle = left_high * right_low + left_low * right_high
    # high * high counts 2**62 times, which is 2. The middle counts 2**31 times: its bits from 30 up reach 2**61.
    middle_low_bits = 61 - _LOW_BITS
    middle_low = (middle & ((1 << middle_low_bits) - 1)) << _LOW_BITS
    product = 2 * left_high * right_high + (middle >> middle_low_bits) + middle_low + _fold(left_low * right_low)
    product = _fold(_fold(product))
    return torch.where(product >= MODULUS, product - MODULUS, product)


def _join(low, high):
    """``low + high * 2**31`` modulo MODULUS, for int64 tensors of any sign."""
    shift = torch.full_like(high, 1 << _LOW_BITS)
    return torch.remainder(torch.remainder(low, MODULUS) + _multiply(torch.remainder(high, MODULUS), shift), MODULUS)


def _powers(ratio, count, device):
    """``ratio**0 .. ratio**(count - 1)`` modulo MODULUS."""
    powers = torch.ones(1, dtype=torch.int64, device=device)
    while powers.numel() < count:
        step = torch.full_like(powers, pow(ratio, powers.numel(), MODULUS))
        powers = torch.cat([powers, _multiply(powers, step)])
    return powers[:count]


class _Axis(NamedTuple):
    size: int
    # Distance between neighbours, in words: in the whole parameter, and in the shard.
    logical_stride: int
    stored_stride: int


class _Box(NamedTuple):
    logical_start: int
    stored_start: int
    axes: Tuple[_Axis, ...]


def _merged(axes):
    """``axes`` without those of one position, and with neighbours that continue each other as one."""
    merged = []
    for axis in axes:
        if axis.size == 1:
            continue
        if merged:
            before = merged[-1]
            if (before.logical_stride == axis.size * axis.logical_stride
                    and before.stored_stride == axis.size * axis.stored_stride):
                merged[-1] = _Axis(before.size * axis.size, axis.logical_stride, axis.stored_stride)
                continue
        merged.append(axis)
    return tuple(merged)


def _box_of(piece: AffinePiece, words_per_element):
    if piece.scale != 1.0:
        raise NotImplementedError(f'Piece {piece} stores its elements scaled, so their bits differ from the '
                                  "parameter's and have no common digest.")
    axes = [
        _Axis(size, logical * words_per_element, stored * words_per_element)
        for size, logical, stored in zip(piece.shape, piece.source_strides, piece.dest_strides)
    ]
    axes.append(_Axis(words_per_element, 1, 1))
    return _Box(piece.source_offset * words_per_element, piece.dest_offset * words_per_element, _merged(axes))


def _stacked(boxes: Sequence[_Box]):
    """The same words as ``boxes``, with equal boxes at equal distances as one box with one more axis.

    ZeRO storage of a column split is one piece per row of the parameter, which would cost one dot product per row.
    """
    starts_by_axes = {}
    for box in boxes:
        starts_by_axes.setdefault(box.axes, []).append((box.logical_start, box.stored_start))
    stacked = []
    for axes, starts in starts_by_axes.items():
        starts.sort()
        first = 0
        while first < len(starts):
            logical_start, stored_start = starts[first]
            count, step = 1, (0, 0)
            if first + 1 < len(starts):
                step = (starts[first + 1][0] - logical_start, starts[first + 1][1] - stored_start)
            # torch has no negative strides, so blocks stored in the opposite order stay apart.
            if step[1] > 0:
                while first + count < len(starts) and starts[first + count] == (logical_start + count * step[0],
                                                                                stored_start + count * step[1]):
                    count += 1
            stacked.append(_Box(logical_start, stored_start, _merged((_Axis(count, *step), ) + axes)))
            first += count
    return stacked


class _Rows(NamedTuple):
    """A box as rows of at most ``_BLOCK_WORDS`` words, all weighted alike up to one factor per row."""
    logical_start: int
    stored_start: int
    outer: Tuple[_Axis, ...]
    inner: Tuple[_Axis, ...]


def _rows_of(box: _Box) -> List[_Rows]:
    outer, inner, room = list(box.axes), [], _BLOCK_WORDS
    while outer and outer[-1].size <= room:
        room //= outer[-1].size
        inner.insert(0, outer.pop())
    if not outer or room == 1:
        return [_Rows(box.logical_start, box.stored_start, tuple(outer), tuple(inner))]
    # Cut the next axis into stretches that still fit, and what is left over.
    axis = outer.pop()
    stretches, left_over = divmod(axis.size, room)
    stretch_axis = _Axis(stretches, axis.logical_stride * room, axis.stored_stride * room)
    rows = [
        _Rows(box.logical_start, box.stored_start, (*outer, stretch_axis),
              (_Axis(room, axis.logical_stride, axis.stored_stride), *inner))
    ]
    if left_over:
        cut = stretches * room
        rest = (_Axis(left_over, axis.logical_stride, axis.stored_stride), *inner)
        rows.append(
            _Rows(box.logical_start + cut * axis.logical_stride, box.stored_start + cut * axis.stored_stride,
                  tuple(outer), rest))
    return rows


def _axis_weights(start, axes, device):
    """The weights of a box's words, in row-major order: a product of one power of BASE per axis."""
    weights = torch.full((1, ), pow(BASE, start, MODULUS), dtype=torch.int64, device=device)
    for axis in axes:
        powers = _powers(pow(BASE, axis.logical_stride, MODULUS), axis.size, device)
        weights = _multiply(weights[:, None], powers[None, :]).view(-1)
    return weights


def _chunks(words, outer_axes):
    """``words`` in order, as views of at most ``_CHUNK_WORDS`` words, cut along its first ``outer_axes`` axes only."""
    if words.numel() <= _CHUNK_WORDS or outer_axes == 0:
        yield words
        return
    slice_words = words.numel() // words.shape[0]
    if slice_words > _CHUNK_WORDS:
        for part in words:
            yield from _chunks(part, outer_axes - 1)
        return
    yield from words.split(_CHUNK_WORDS // slice_words)


def _as_words(shard):
    # Signed, so that no word needs masking after it is widened. A tensor of one-byte elements has byte-sized words.
    word_type = torch.int8 if shard.element_size() == 1 else torch.int16
    return shard.view(-1).view(word_type)


def _has_float64(device):
    try:
        torch.zeros(1, dtype=torch.float64, device=device)
    except (TypeError, RuntimeError):
        return False
    return True


class _Float64Sums:
    """The plain and the weighted sums of rows of words as one matrix product."""

    @staticmethod
    def split(weights):
        """One column per sum: ones, and each part of the weights."""
        _, second, third = _PART_STARTS
        parts = [weights & ((1 << second) - 1), (weights >> second) & ((1 << (third - second)) - 1), weights >> third]
        return torch.stack([torch.ones_like(weights), *parts], dim=1).to(torch.float64)

    @staticmethod
    def add_up(rows, weights):
        return rows.to(torch.float64) @ weights

    @staticmethod
    def join(sums):
        """The plain sums, and the weighted ones as ``low + high * 2**31``."""
        total, first, second, third = sums.to(torch.int64).unbind(1)
        _, second_start, third_start = _PART_STARTS
        # The second part starts below bit 31, so its lowest bits belong to the low half.
        below = _LOW_BITS - second_start
        low = first + ((second & ((1 << below) - 1)) << second_start)
        high = (second >> below) + (third << (third_start - _LOW_BITS))
        return total, low, high


class _IntegerSums:
    """The same sums on a device without float64."""

    @staticmethod
    def split(weights):
        return weights & _LOW_MASK, weights >> _LOW_BITS

    @staticmethod
    def add_up(rows, weights):
        low_weights, high_weights = weights
        rows = rows.to(torch.int64)
        return torch.stack([rows.sum(1), (rows * low_weights).sum(1), (rows * high_weights).sum(1)], dim=1)

    @staticmethod
    def join(sums):
        return sums.unbind(1)


class _Program:
    """What one rank does to digest its shards, prepared once: which rows to sum, and the factor of each row."""

    def __init__(self, boxes_by_name, group_of_box, device, weights_by_axes):
        self.device = device
        self._sums = _Float64Sums if _has_float64(device) else _IntegerSums
        self._rows = []
        row_weights, row_groups = [], []
        for name, boxes in boxes_by_name.items():
            for box, group in zip(boxes, group_of_box[name]):
                for rows in _rows_of(box):
                    strides = tuple((axis.size, axis.logical_stride) for axis in rows.inner)
                    key = (device, self._sums, strides)
                    if key not in weights_by_axes:
                        weights_by_axes[key] = self._sums.split(_axis_weights(0, rows.inner, device))
                    self._rows.append((name, rows, weights_by_axes[key]))
                    factors = _axis_weights(rows.logical_start, rows.outer, device)
                    row_weights.append(factors)
                    row_groups.append(torch.full_like(factors, group))
        empty = torch.empty(0, dtype=torch.int64, device=device)
        self._row_weights = torch.cat([empty, *row_weights])
        self._row_groups = torch.cat([empty, *row_groups])

    def run(self, shards, rounded_to, group_count):
        if not self._rows:
            return torch.zeros(group_count, 2, dtype=torch.int64, device=self.device)
        # A shard to round has as many elements as its rounded copy has words.
        words = {name: shard if name in rounded_to else _as_words(shard) for name, shard in shards.items()}
        sums = []
        for name, rows, weights in self._rows:
            axes = rows.outer + rows.inner
            block_words = math.prod(axis.size for axis in rows.inner)
            box = torch.as_strided(words[name], [axis.size for axis in axes], [axis.stored_stride for axis in axes],
                                   words[name].storage_offset() + rows.stored_start)
            for chunk in _chunks(box, len(rows.outer)):
                # A copy when the block is not contiguous in the shard, as in a transposed one.
                chunk = chunk.reshape(-1, block_words)
                if name in rounded_to:
                    chunk = chunk.to(rounded_to[name]).view(torch.int16)
                sums.append(self._sums.add_up(chunk, weights))
        total, low, high = self._sums.join(torch.cat(sums))
        keyed = _multiply(_join(low, high), self._row_weights)

        # Numbers up to 2**61 overflow when more than a few add up, so their halves are added apart.
        def add_up(values):
            return torch.zeros(group_count, dtype=torch.int64,
                               device=self.device).index_add_(0, self._row_groups, values)

        return torch.stack([
            torch.remainder(add_up(total), MODULUS),
            _join(add_up(keyed & _LOW_MASK), add_up(keyed >> _LOW_BITS)),
        ],
                           dim=1)


def _holder_sets(pieces):
    """The sets of ranks that hold the elements of ``pieces``, in an order that doesn't depend on the rank."""
    return sorted({piece.locations for piece in pieces if piece.numel}, key=sorted)


class StateDigester:
    """Digests named parameters from the shards that the ranks of ``maps`` hold.

    ``maps[name]`` says who holds which part of parameter ``name``, keyed by rank, and every rank passes the same maps
    in the same order. A shard is a contiguous tensor, laid out as its map says.

    Every rank computes :meth:`local` from its own shards alone, and :meth:`combine` makes the digests from the parts
    after two all-reduces. Ranks that hold the same elements must have computed the same digest of them, so it also
    finds copies that differ. :meth:`disagreements` then names their holders.

    The powers that weight the words take up to 2 MiB for every different shape of a block. Digesters that are given
    the same dictionary as ``weights`` keep them there, once for all of them.
    """

    def __init__(self, maps: Mapping[str, ParamAffineMap], rank: int, weights: Optional[Dict] = None):
        self._maps = dict(maps)
        self._rank = rank
        self._weights = {} if weights is None else weights
        # Elements with the same holders are summed together: that is all a comparison of the copies needs.
        self._shared: List[Tuple[str, FrozenSet[int]]] = []
        self._held: List[Tuple[str, FrozenSet[int]]] = []
        shared_by_map = {}
        for name, affine_map in self._maps.items():
            # The states of one parameter have the same map, and a map has pieces for every rank.
            if id(affine_map) not in shared_by_map:
                pieces = itertools.chain.from_iterable(affine_map.pieces_by_rank.values())
                shared_by_map[id(affine_map)] = [ranks for ranks in _holder_sets(pieces) if len(ranks) > 1]
            self._shared.extend((name, ranks) for ranks in shared_by_map[id(affine_map)])
            self._held.extend((name, ranks) for ranks in _holder_sets(affine_map.pieces_by_rank.get(rank, ())))
        self._held_index = {group: index for index, group in enumerate(self._held)}
        # One program per device that holds shards: ZeRO-Offload keeps some states on the host.
        self._programs: List[Tuple[List[str], _Program]] = []
        self._prepared_for = None
        # Where this rank's groups go in the two tensors it sends. Only a group's first holder adds it to the sums.
        name_index = {name: index for index, name in enumerate(self._maps)}
        shared_index = {group: index for index, group in enumerate(self._shared)}
        self._added = [(row, name_index[name]) for row, (name, ranks) in enumerate(self._held) if min(ranks) == rank]
        self._compared = [(row, shared_index[group]) for row, group in enumerate(self._held) if group in shared_index]

    def local(self,
              shards: Mapping[str, torch.Tensor],
              rounded_to: Optional[Mapping[str, torch.dtype]] = None) -> LocalPart:
        """This rank's part, without communication.

        A shard named in ``rounded_to`` counts as its copy in that two-byte dtype, which is made a chunk at a time.
        """
        rounded_to = rounded_to or {}
        held = {name: shards[name] for name, affine_map in self._maps.items() if self._rank in affine_map.shard_shapes}
        # (words per element, device) of what is digested
        prepared_for = {
            name: (1 if name in rounded_to else max(1,
                                                    shard.element_size() // 2), shard.device)
            for name, shard in held.items()
        }
        if self._prepared_for != prepared_for:
            self._programs = self._prepare(prepared_for)
            self._prepared_for = prepared_for
        digests = torch.zeros(len(self._held), 2, dtype=torch.int64)
        for names, program in self._programs:
            device_digests = program.run({name: held[name] for name in names}, rounded_to, len(self._held))
            digests = torch.remainder(digests.to(device_digests.device) + device_digests, MODULUS)

        def rows_of(pairs):
            return torch.tensor(pairs, dtype=torch.int64, device=digests.device).view(-1, 2).unbind(1)

        # In halves, because the digests of more than four ranks could add up past int64.
        sums = digests.new_zeros(len(self._maps), 4)
        held_rows, name_rows = rows_of(self._added)
        sums.index_add_(0, name_rows, torch.cat([digests & _LOW_MASK, digests >> _LOW_BITS], dim=1)[held_rows])
        # The maximum of the digests and of their negatives tells the largest copy and the smallest.
        copies = digests.new_full((len(self._shared), 4), _NOT_HELD)
        held_rows, shared_rows = rows_of(self._compared)
        copies[shared_rows] = torch.cat([digests, -digests], dim=1)[held_rows]
        return LocalPart(sums, copies)

    def _prepare(self, prepared_for):
        boxes_by_name, group_of_box = {}, {}
        for name, (words_per_element, _) in prepared_for.items():
            boxes_by_group = {}
            for piece in self._maps[name].pieces_by_rank[self._rank]:
                if piece.numel:
                    group = self._held_index[name, piece.locations]
                    boxes_by_group.setdefault(group, []).append(_box_of(piece, words_per_element))
            boxes_by_name[name], group_of_box[name] = [], []
            for group, boxes in boxes_by_group.items():
                stacked = _stacked(boxes)
                boxes_by_name[name].extend(stacked)
                group_of_box[name].extend([group] * len(stacked))
        names_by_device = {}
        for name, (_, device) in prepared_for.items():
            names_by_device.setdefault(device, []).append(name)
        return [(names, _Program({name: boxes_by_name[name]
                                  for name in names}, group_of_box, device, self._weights))
                for device, names in names_by_device.items()]

    def combine(self, sums: torch.Tensor, copies: torch.Tensor) -> StateDigests:
        """The digests, from the sum over all ranks of their ``sums`` and the maximum of their ``copies``."""
        largest, negated_smallest = copies[:, :2], copies[:, 2:]
        differing = (largest + negated_smallest).any(dim=1).nonzero().view(-1).tolist()
        unsettled = {self._shared[row][0] for row in differing}
        digests = _join(sums[:, :2], sums[:, 2:]).tolist()
        return StateDigests(
            {
                name: Digest(*digest)
                for name, digest in zip(self._maps, digests) if name not in unsettled
            }, differing)

    def disagreements(self, differing: Sequence[int], sums: torch.Tensor,
                      copies_by_rank: Mapping[int, torch.Tensor]) -> List[Disagreement]:
        """Who holds what on the rows ``differing``, from those rows of every rank's own ``copies``.

        ``sums`` are those that :meth:`combine` took.
        """
        rows_by_rank = {rank: rows[:, :2].tolist() for rank, rows in copies_by_rank.items()}
        counted = dict(zip(self._maps, _join(sums[:, :2], sums[:, 2:]).tolist()))
        found = []
        for index, row in enumerate(differing):
            name, holders = self._shared[row]
            # The sums counted the copy of the first holder.
            first = rows_by_rank[min(holders)][index]
            by_rank = {}
            for rank in sorted(holders):
                copy = rows_by_rank[rank][index]
                by_rank[rank] = Digest(*((whole - one + other) % MODULUS
                                         for whole, one, other in zip(counted[name], first, copy)))
            found.append(Disagreement(name, by_rank))
        return found


def locate_change(before: Digest, after: Digest, word_count: int) -> Optional[Tuple[int, int]]:
    """``(position, difference)`` of the one word that differs, or ``None`` if more than one does.

    Changing the word at ``position`` by ``difference`` changes the total by ``difference`` and the keyed sum by
    ``difference * BASE**position``, so their quotient is a power of BASE, and its exponent is the position. The
    quotient of several changes is one of the ``word_count`` powers only by chance, out of ``2**61`` values.
    """
    difference = (after.total - before.total) % MODULUS
    if difference > MODULUS // 2:
        difference -= MODULUS
    if difference == 0 or abs(difference) >= 1 << 16:
        return None
    power = (after.keyed - before.keyed) * pow(difference, -1, MODULUS) % MODULUS
    # Baby-step giant-step: write the position as i * step + j, and meet in the middle.
    step = math.isqrt(word_count) + 1
    small_powers, current = {}, 1
    for exponent in range(step):
        small_powers[current] = exponent
        current = current * BASE % MODULUS
    back = pow(current, -1, MODULUS)
    for giant in range(step):
        if power in small_powers:
            position = giant * step + small_powers[power]
            return (position, difference) if position < word_count else None
        power = power * back % MODULUS
    return None
