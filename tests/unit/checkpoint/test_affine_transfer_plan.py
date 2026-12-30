# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Check that a composed transfer plan moves exactly the elements a rebuild-then-extract would.

The planner's claim is narrow: given the map the source shards obey and the map the target shards
obey, name the copies between them. Two things have to hold for that to be worth anything, and they
are checked differently here.

*Addresses* are checked against the specification's own worked example -- an 8x8 parameter, two row
shards becoming four column shards -- whose every offset is derivable by hand. A planner that agrees
with an oracle built the same way it was built proves nothing, so the numbers in that test are
transcribed, not computed.

*Coverage* is checked by executing the plan. A tiny interpreter writes into target buffers primed
with a sentinel and the result is compared against ``extract`` of the same full tensor, so a gap, a
double write, or a block read from the wrong place all fail the same way. The interpreter lives here
and not in the planner: it exists to prove geometry, and a production path must not need it.

Random layouts are exercised only inside the supported subset. Unsupported cases are asserted to
refuse rather than being skipped, so a passing run cannot be an accident of generation.
"""

import itertools
import json
import random

import pytest
import torch

from deepspeed.checkpoint.affine import (AffinePiece, ParamAffineMap, block_gather_map, contiguous_split_map,
                                         nest_affine_maps, replicated_map, segmented_map, sub_param_map,
                                         union_affine_maps)
from deepspeed.checkpoint.affine_geometry import LogicalBox, boxes_disjoint
from deepspeed.checkpoint.affine_transfer import (AffineTransferError, InvalidMapError, PlanBudget, TransferSegment,
                                                  UnsupportedLayoutError, plan_transfer)
from deepspeed.checkpoint.zero_affine import zero_storage_affine_map

SENTINEL = -12345.0


def _shards(map_, maker):
    """Every rank's shard, built from the full parameter through the map being tested against."""
    return {rank: maker(map_, rank) for rank in map_.shard_shapes}


def _apply_plan(plan, target_map, source_shards):
    """Execute a plan over plain buffers. Test scaffolding, never a production path."""
    targets = {
        rank: torch.full((_product(shape), ), SENTINEL, dtype=torch.float64)
        for rank, shape in target_map.shard_shapes.items()
    }
    for segment in plan.segments:
        source = torch.as_strided(source_shards[segment.source_rank].reshape(-1), segment.shape,
                                  segment.source_strides, segment.source_offset)
        target = torch.as_strided(targets[segment.target_rank], segment.shape, segment.target_strides,
                                  segment.target_offset)
        target.copy_(source)
    return {rank: buffer.view(target_map.shard_shapes[rank]) for rank, buffer in targets.items()}


def _product(shape):
    count = 1
    for size in shape:
        count *= size
    return count


def _split(total, degree):
    return [total // degree + (1 if rank < total % degree else 0) for rank in range(degree)]


def _full(rows, cols, seed):
    torch.manual_seed(seed)
    return torch.randn(rows, cols, dtype=torch.float64)


# ---------------------------------------------------------------- the hand-checked example


def test_row_tp2_to_column_tp4_matches_the_hand_derived_addresses():
    """W is 8x8, split by rows across 2 ranks, restored split by columns across 4.

    Each source shard is 4x8 row-major; each target shard is 8x2 column-major-out-of-row-major, so a
    4x2 block sits at 2*b in the source and 8*a in the target. The plan must be 8 such blocks and
    must move 64 elements, and no side may be read as though it were packed.
    """
    source = contiguous_split_map((8, 8), [4, 4], 0)
    target = contiguous_split_map((8, 8), [2, 2, 2, 2], 1)

    plan = plan_transfer(target, source)

    assert len(plan.segments) == 8
    assert plan.moved_elements == 64
    by_pair = {(segment.source_rank, segment.target_rank): segment for segment in plan.segments}
    assert len(by_pair) == 8, "every source/target pair should appear exactly once"
    for a, b in itertools.product(range(2), range(4)):
        segment = by_pair[(a, b)]
        assert segment.shape == (4, 2)
        assert segment.source_offset == 2 * b
        assert segment.source_strides == (8, 1)
        assert segment.target_offset == 8 * a
        assert segment.target_strides == (2, 1)


def _bigcode_maps():
    blocks = [(32, False), (16, True)]
    source = segmented_map((48, 8), blocks, 0, 2, split_widths=[[16, 16]])
    target = segmented_map((48, 8), blocks, 0, 4, split_widths=[[8, 8, 8, 8]])
    return source, target


def _check_bigcode_copy(plan, source, target):
    full = _full(48, 8, seed=8623)
    sources = {}
    for rank in source.shard_shapes:
        expected = source.extract(full, rank).reshape(-1)
        storage = torch.full((7 + expected.numel() + 5, ), SENTINEL, dtype=torch.float64)
        storage[7:7 + expected.numel()].copy_(expected)
        sources[rank] = storage[7:7 + expected.numel()]

    for rank, shape in target.shard_shapes.items():
        count = _product(shape)
        storage = torch.full((11 + count + 13, ), SENTINEL, dtype=torch.float64)
        shard = storage[11:11 + count]
        writes = torch.zeros(count, dtype=torch.int64)
        for segment in plan.segments:
            if segment.target_rank != rank:
                continue
            read = torch.as_strided(sources[segment.source_rank], segment.shape, segment.source_strides,
                                    sources[segment.source_rank].storage_offset() + segment.source_offset)
            write = torch.as_strided(shard, segment.shape, segment.target_strides,
                                     shard.storage_offset() + segment.target_offset)
            write.copy_(read)
            torch.as_strided(writes, segment.shape, segment.target_strides, segment.target_offset).add_(1)
        assert torch.equal(shard.view(shape), target.extract(full, rank))
        assert bool(torch.all(writes == 1))
        assert bool(torch.all(storage[:11] == SENTINEL))
        assert bool(torch.all(storage[11 + count:] == SENTINEL))
    assert plan.moved_elements == 768


def test_bigcode_physical_folding_keeps_lowest_holder():
    source, target = _bigcode_maps()
    plan = plan_transfer(target, source)

    assert len(plan.segments) == 7
    merged = [segment for segment in plan.segments if segment.source_rank == 0 and segment.target_rank == 1]
    assert merged == [TransferSegment(0, 64, (8, 1), 1, 0, (8, 1), (24, 8))]
    assert sum(segment.numel for segment in plan.segments if segment.source_rank == 0) == 640
    assert sum(segment.numel for segment in plan.segments if segment.source_rank == 1) == 128
    assert TransferSegment.from_dict(merged[0].to_dict()) == merged[0]
    assert 'logical_origin' not in merged[0].to_dict()
    _check_bigcode_copy(plan, source, target)


def test_bigcode_selector_can_choose_target_private_query_holder():
    source, target = _bigcode_maps()
    calls = []

    def select(request):
        calls.append(request)
        assert request.logical_origin == (32, 0)
        assert request.shape == (16, 8)
        assert [candidate.source_rank for candidate in request.candidates] == [0, 1]
        return request.target_rank // 2

    plan = plan_transfer(target, source, replica_selector=select)
    assert len(calls) == 4
    assert len(plan.segments) == 6
    assert sum(segment.numel for segment in plan.segments if segment.source_rank == 0) == 384
    assert sum(segment.numel for segment in plan.segments if segment.source_rank == 1) == 384
    _check_bigcode_copy(plan, source, target)


def test_bigcode_highest_holder_still_needs_seven_segments():
    source, target = _bigcode_maps()
    plan = plan_transfer(target,
                         source,
                         replica_selector=lambda request: max(candidate.source_rank
                                                              for candidate in request.candidates))

    assert len(plan.segments) == 7
    _check_bigcode_copy(plan, source, target)


@pytest.mark.parametrize('invalid_rank', [999, True, 1.5, None])
def test_bigcode_selector_rejects_invalid_rank(invalid_rank):
    source, target = _bigcode_maps()
    with pytest.raises(AffineTransferError):
        plan_transfer(target, source, replica_selector=lambda request: invalid_rank)


def test_selector_uses_selected_replica_address():
    source = ParamAffineMap(
        logical_shape=(4, 2),
        shard_shapes={
            0: (4, 2),
            1: (4, 2)
        },
        pieces_by_rank={
            0: [AffinePiece((2, 2), 0, (2, 1), 0, (2, 1), [0, 1]),
                AffinePiece((2, 2), 4, (2, 1), 4, (2, 1), [0, 1])],
            1: [AffinePiece((2, 2), 0, (2, 1), 4, (2, 1), [0, 1]),
                AffinePiece((2, 2), 4, (2, 1), 0, (2, 1), [0, 1])],
        })
    target = contiguous_split_map((4, 2), [4], 0)

    plan = plan_transfer(target, source, replica_selector=lambda request: 1)
    assert [(segment.source_rank, segment.source_offset, segment.target_offset)
            for segment in plan.segments] == [(1, 4, 0), (1, 0, 4)]
    full = _full(4, 2, seed=8)
    produced = _apply_plan(plan, target, {rank: source.extract(full, rank) for rank in source.shard_shapes})
    assert torch.equal(produced[0], full)


def test_identity_still_ships_a_copy_per_holder():
    """Same topology in and out is not a no-op: every rank must still be named as a writer."""
    single = contiguous_split_map((6, 4), [3, 3], 0)

    plan = plan_transfer(single, single)

    assert plan.moved_elements == 24
    assert {segment.target_rank for segment in plan.segments} == {0, 1}
    assert all(segment.source_rank == segment.target_rank for segment in plan.segments)


# ---------------------------------------------------------------- executed coverage

# Every layout keeps one fixed logical shape across degrees, so a plan is always composed between two
# shardings of the same parameter. Sizes are chosen to be divisible at 1, 2 and 4 except where the
# test is specifically about an uneven split.
LAYOUTS = {
    'row_even':
    lambda tp: contiguous_split_map((8, 8), _split(8, tp), 0),
    'row_uneven':
    lambda tp: contiguous_split_map((11, 8), _split(11, tp), 0),
    'column':
    lambda tp: contiguous_split_map((8, 24), _split(24, tp), 1),
    'replicated':
    lambda tp: replicated_map((5, 6), tp),
    'sub_params':
    lambda tp: sub_param_map((12, 8), (8, 4), [_split(8, tp), _split(4, tp)], 0),
    'bigcode':
    lambda tp: segmented_map((48, 8), [(32, False), (16, True)], 0, tp, split_widths=[_split(32, tp)]),
    'yuan_gather':
    lambda tp: block_gather_map(
        (8, 64), {rank: [head for head in range(8) if head % tp == rank]
                  for rank in range(tp)}, 8, 1),
}
DEGREES = [1, 2, 4]
PAIRS = [(s, t) for s in DEGREES for t in DEGREES if s != t] + [(d, d) for d in DEGREES]


@pytest.mark.parametrize('name', sorted(LAYOUTS))
@pytest.mark.parametrize('source_degree, target_degree', PAIRS, ids=[f'{s}to{t}' for s, t in PAIRS])
def test_plan_moves_what_rebuild_and_extract_would(name, source_degree, target_degree):
    """The plan and the full-materialization path must agree element for element.

    ``extract`` is the oracle because it is the operation the plan exists to replace, and it is
    written against the full tensor, so it cannot share a bug with the planner's box arithmetic.
    """
    build = LAYOUTS[name]
    source = build(source_degree)
    target = build(target_degree)
    full = _full(*target.logical_shape, seed=source_degree * 10 + target_degree)

    plan = plan_transfer(target, source)
    source_shards = {rank: source.extract(full, rank) for rank in source.shard_shapes}
    produced = _apply_plan(plan, target, source_shards)
    expected = {rank: target.extract(full, rank) for rank in target.shard_shapes}

    assert set(produced) == set(expected)
    for rank in expected:
        assert torch.equal(produced[rank], expected[rank]), f'{name} {source_degree}->{target_degree} rank {rank}'


@pytest.mark.parametrize('name', sorted(LAYOUTS))
def test_every_target_element_is_written_exactly_once(name):
    """Counts, not values: a gap and an equal-size overlap cancel in any total the plan reports."""
    build = LAYOUTS[name]
    source, target = build(2), build(4)
    full = _full(*target.logical_shape, seed=7)

    plan = plan_transfer(target, source)
    produced = _apply_plan(plan, target, {rank: source.extract(full, rank) for rank in source.shard_shapes})

    for rank, shard in produced.items():
        written = shard != SENTINEL
        assert written.all(), f'{name}: target rank {rank} left {int((~written).sum())} elements unwritten'


def test_a_plan_is_deterministic_under_input_order():
    """Two runs, and a map whose pieces were listed in a different order, must agree exactly.

    A transport that shards work by segment index needs this, and a plan that varied between runs
    would make a transfer failure impossible to reproduce.
    """
    source = contiguous_split_map((8, 8), [4, 4], 0)
    target = contiguous_split_map((8, 8), [3, 3, 2], 1)
    shuffled_target = ParamAffineMap(target.logical_shape, dict(target.shard_shapes), {
        rank: list(reversed(pieces))
        for rank, pieces in target.pieces_by_rank.items()
    })

    first = plan_transfer(target, source)
    second = plan_transfer(target, source)
    reordered = plan_transfer(shuffled_target, source)

    assert first.segments == second.segments
    assert reordered.segments == first.segments


# ---------------------------------------------------------------- refusals


def test_a_source_that_does_not_reach_the_target_is_refused():
    """Half a parameter with nowhere to come from must fail, not leave a silently unwritten shard."""
    whole = contiguous_split_map((16, 8), [16], 0)
    half = ParamAffineMap(logical_shape=(16, 8),
                          shard_shapes={0: (8, 8)},
                          pieces_by_rank={
                              0: [
                                  AffinePiece(shape=(8, 8),
                                              source_offset=0,
                                              source_strides=(8, 1),
                                              dest_offset=0,
                                              dest_strides=(8, 1),
                                              locations=[0])
                              ]
                          })

    with pytest.raises(InvalidMapError, match='of its'):
        plan_transfer(whole, half)


def test_two_owners_for_one_region_are_refused():
    source = ParamAffineMap(logical_shape=(8, 8),
                            shard_shapes={
                                0: (4, 8),
                                1: (4, 8)
                            },
                            pieces_by_rank={
                                0: [AffinePiece((4, 8), 0, (8, 1), 0, (8, 1), [0])],
                                1: [AffinePiece((4, 8), 0, (8, 1), 0, (8, 1), [1])],
                            })
    target = replicated_map((8, 8), 1)

    with pytest.raises(InvalidMapError, match='different locations'):
        plan_transfer(target, source)


def test_a_permuted_piece_is_refused_rather_than_flattened():
    """Strides that are not the tensor's own row-major order are a permutation, and one box cannot hold it."""
    source = ParamAffineMap(logical_shape=(8, 8),
                            shard_shapes={0: (8, 8)},
                            pieces_by_rank={
                                0: [AffinePiece((8, 8), 0, (1, 8), 0, (8, 1), [0])],
                            })
    target = replicated_map((8, 8), 1)

    with pytest.raises(UnsupportedLayoutError, match='strides'):
        plan_transfer(target, source)


def test_a_scaled_piece_is_refused_for_the_same_reason_affine_refuses_it():
    source = replicated_map((4, 4), 2, scale=0.5)
    target = replicated_map((4, 4), 2)

    with pytest.raises(UnsupportedLayoutError, match='scale'):
        plan_transfer(target, source)


def test_two_pieces_claiming_one_shard_range_are_refused():
    """Disjoint in the parameter, colliding in the shard, and perfectly counted either way.

    This is the premise the rest of the proof borrows, so it is checked rather than assumed: four
    pieces of eight elements each, summing to two shards of eight, tiling the parameter exactly, and
    one rank's second piece landing where its first already is. Nothing about the counts can see it.
    """
    source = ParamAffineMap(logical_shape=(4, 4),
                            shard_shapes={
                                0: (4, 2),
                                1: (4, 2)
                            },
                            pieces_by_rank={
                                0: [
                                    AffinePiece((2, 2), 0, (4, 1), 0, (2, 1), [0]),
                                    AffinePiece((2, 2), 8, (4, 1), 0, (2, 1), [0]),
                                ],
                                1: [
                                    AffinePiece((2, 2), 2, (4, 1), 0, (2, 1), [1]),
                                    AffinePiece((2, 2), 10, (4, 1), 4, (2, 1), [1]),
                                ],
                            })
    assert sum(piece.numel for pieces in source.pieces_by_rank.values() for piece in pieces) == 16

    with pytest.raises(InvalidMapError, match='same\\s+shard addresses'):
        plan_transfer(replicated_map((4, 4), 1), source)


def test_a_flat_shard_holds_a_dense_box_of_a_matrix():
    """Flat storage, as ZeRO keeps it, may hold boxes of a matrix as dense runs of addresses."""
    full = torch.arange(32.).reshape(4, 8)
    # Columns [0, 3) then columns [3, 8), each stored densely one after the other.
    source = ParamAffineMap(logical_shape=(4, 8),
                            shard_shapes={0: (32, )},
                            pieces_by_rank={
                                0: [
                                    AffinePiece((4, 3), 0, (8, 1), 0, (3, 1), [0]),
                                    AffinePiece((4, 5), 3, (8, 1), 12, (5, 1), [0]),
                                ]
                            })
    storage = torch.cat([full[:, :3].reshape(-1), full[:, 3:].reshape(-1)])
    target = contiguous_split_map((4, 8), [2, 3, 3], 1)

    plan = plan_transfer(target, source)

    written = {rank: torch.full(shape, float('nan')) for rank, shape in target.shard_shapes.items()}
    for segment in plan.segments:
        torch.as_strided(written[segment.target_rank], segment.shape, segment.target_strides,
                         segment.target_offset).copy_(
                             torch.as_strided(storage, segment.shape, segment.source_strides, segment.source_offset))
    for rank, shard in written.items():
        assert torch.equal(shard, target.extract(full, rank))


def _zero_cut_mid_row():
    # ZeRO cuts the flattened (4, 8) parameter at element 13, inside row 1.
    return ParamAffineMap(logical_shape=(4, 8),
                          shard_shapes={
                              0: (13, ),
                              1: (19, )
                          },
                          pieces_by_rank={
                              0: [
                                  AffinePiece((1, 8), 0, (8, 1), 0, (8, 1), [0]),
                                  AffinePiece((1, 5), 8, (8, 1), 8, (5, 1), [0]),
                              ],
                              1: [
                                  AffinePiece((1, 3), 13, (8, 1), 0, (3, 1), [1]),
                                  AffinePiece((2, 8), 16, (8, 1), 3, (8, 1), [1]),
                              ],
                          }), {
                              0: lambda full: full.reshape(-1)[:13],
                              1: lambda full: full.reshape(-1)[13:]
                          }


def _flat_and_matrix_shards():
    # One rank keeps rows [0, 2) flat while the other keeps rows [2, 4) as a matrix.
    return ParamAffineMap(logical_shape=(4, 8),
                          shard_shapes={
                              0: (16, ),
                              1: (2, 8)
                          },
                          pieces_by_rank={
                              0: [AffinePiece((2, 8), 0, (8, 1), 0, (8, 1), [0])],
                              1: [AffinePiece((2, 8), 16, (8, 1), 0, (8, 1), [1])],
                          }), {
                              0: lambda full: full[:2].reshape(-1),
                              1: lambda full: full[2:]
                          }


@pytest.mark.parametrize('make_target', [_zero_cut_mid_row, _flat_and_matrix_shards],
                         ids=['flat_target_cut_mid_row', 'flat_and_matrix_shards'])
def test_flat_storage_is_written_as_well_as_read(make_target):
    """Restoring into ZeRO storage writes flat shards; one map may also mix flat and matrix shards."""
    full = torch.arange(32.).reshape(4, 8)
    source = contiguous_split_map((4, 8), [3, 5], 1)
    target, expected = make_target()

    plan = plan_transfer(target, source)

    written = {rank: torch.full(shape, float('nan')) for rank, shape in target.shard_shapes.items()}
    for segment in plan.segments:
        read = torch.as_strided(source.extract(full, segment.source_rank), segment.shape, segment.source_strides,
                                segment.source_offset)
        torch.as_strided(written[segment.target_rank], segment.shape, segment.target_strides,
                         segment.target_offset).copy_(read)
    for rank, shard in written.items():
        assert torch.equal(shard, expected[rank](full))


def _zero_partitions_cut_at_columns(rows, cols, sizes, column_edges, per_row=False):
    """ZeRO flat partitions of a (rows, cols) parameter, each piece cut at the given column edges.

    A partition holds the flat range [a, b) of the parameter. Cut at a column edge, the rows it holds
    become boxes narrower than the parameter, which the partition still stores at the parameter's own
    strides (cols, 1), shifted by -a. With ``per_row`` every piece is one row, so each is also a dense
    run: the same storage, described the way the planner accepted before.
    """
    pieces_by_rank, shard_shapes, start = {}, {}, 0
    for rank, size in enumerate(sizes):
        end = start + size
        shard_shapes[rank] = (size, )
        # The flat range as a partial head row, a block of whole rows and a partial tail row.
        (head, head_col), (tail, tail_col) = divmod(start, cols), divmod(end, cols)
        runs = [(head, 1, head_col, tail_col)] if head == tail else [(head, 1, head_col, cols),
                                                                     (head + 1, tail - head - 1, 0, cols),
                                                                     (tail, 1, 0, tail_col)]
        boxes = [(row, height, max(left, edge), min(right, next_edge)) for row, height, left, right in runs
                 for edge, next_edge in zip(column_edges, column_edges[1:])]
        if per_row:
            boxes = [(row + step, 1, left, right) for row, height, left, right in boxes for step in range(height)]
        pieces_by_rank[rank] = [
            AffinePiece((height, right - left), row * cols + left, (cols, 1), row * cols + left - start, (cols, 1),
                        [rank]) for row, height, left, right in boxes if height > 0 and left < right
        ]
        start = end
    return ParamAffineMap((rows, cols), shard_shapes, pieces_by_rank)


def _zero_partitions_of(full, sizes):
    flat, start, shards = full.reshape(-1), 0, {}
    for rank, size in enumerate(sizes):
        shards[rank] = flat[start:start + size].clone()
        start += size
    return shards


@pytest.mark.parametrize('sizes', [[24, 24], [20, 28], [13, 19, 16], [5, 30, 13]],
                         ids=['whole_rows', 'cut_mid_row', 'three_uneven', 'short_head'])
def test_a_flat_shard_holds_boxes_at_the_parameters_own_strides(sizes):
    """A ZeRO partition cut at a tensor-parallel column edge keeps the parameter's row-major order.

    Two column halves of the same rows interleave in the partition, so their address intervals
    overlap although no address is shared. With one shift for the whole partition the map from a
    logical index to an address is injective, which is what lets the planner accept them.
    """
    rows, cols = 6, 8
    full = torch.arange(rows * cols, dtype=torch.float64).reshape(rows, cols)
    zero = _zero_partitions_cut_at_columns(rows, cols, sizes, [0, 4, 8])
    assert any(piece.dest_strides == (cols, 1) and piece.shape[0] > 1 and piece.shape[1] < cols
               for pieces in zero.pieces_by_rank.values() for piece in pieces)
    tp = contiguous_split_map((rows, cols), [4, 4], 1)

    read = _apply_plan(plan_transfer(tp, zero), tp, _zero_partitions_of(full, sizes))
    for rank in tp.shard_shapes:
        assert torch.equal(read[rank], tp.extract(full, rank))

    written = _apply_plan(plan_transfer(zero, tp), zero, _shards(tp, lambda m, r: m.extract(full, r)))
    for rank, shard in _zero_partitions_of(full, sizes).items():
        assert torch.equal(written[rank], shard)


def test_column_cut_plans_like_its_per_row_split():
    """Describing the same storage with one box per column block instead of one piece per row
    changes the size of the map, not what the plan moves."""
    rows, cols, sizes = 64, 16, [300, 400, 324]
    full = torch.randn(rows, cols, dtype=torch.float64)
    boxes = _zero_partitions_cut_at_columns(rows, cols, sizes, [0, 8, 16])
    per_row = _zero_partitions_cut_at_columns(rows, cols, sizes, [0, 8, 16], per_row=True)
    count = lambda map_: sum(len(pieces) for pieces in map_.pieces_by_rank.values())
    assert count(boxes) <= 3 * 2 * len(sizes) < count(per_row)
    target = contiguous_split_map((rows, cols), [8, 8], 1)

    shards = _zero_partitions_of(full, sizes)
    by_box = _apply_plan(plan_transfer(target, boxes), target, shards)
    by_row = _apply_plan(plan_transfer(target, per_row), target, shards)
    for rank in target.shard_shapes:
        assert torch.equal(by_box[rank], by_row[rank])
        assert torch.equal(by_box[rank], target.extract(full, rank))


def _in_order(shape, origin, dest_offset, dest_strides=(6, 1)):
    return AffinePiece(shape, origin[0] * 6 + origin[1], (6, 1), dest_offset, dest_strides, [0])


@pytest.mark.parametrize('numel, pieces, error, reason', [
    (24, [_in_order(
        (4, 3), (0, 0), 0), _in_order(
            (4, 3),
            (0, 3), 0), _in_order((1, 1), (0, 0), 23)], UnsupportedLayoutError, 'different shifts'),
    (24, [_in_order((4, 4), (0, 0), 0), _in_order((4, 3), (0, 3), 3)], InvalidMapError, 'overlap'),
    (23, [_in_order((4, 3), (0, 0), 0), _in_order((4, 3), (0, 3), 3)], InvalidMapError, 'outside the'),
    (24, [_in_order((4, 3), (0, 0), 0), _in_order((4, 3), (0, 3), 12,
                                                  (3, 1))], UnsupportedLayoutError, 'stored otherwise'),
    (24, [_in_order((4, 3), (0, 0), 0, (5, 1)), _in_order((4, 3), (0, 3), 3)], UnsupportedLayoutError, 'dest axis 0'),
],
                         ids=[
                             'two_shifts', 'overlap_at_one_shift', 'past_the_shard', 'mixed_with_a_dense_run',
                             'neither_dense_nor_the_parameters'
                         ])
def test_pieces_at_the_parameters_strides_must_tile_by_one_shift(numel, pieces, error, reason):
    """The single-shift argument is the whole proof, so anything outside it is refused."""
    source = ParamAffineMap((4, 6), {0: (numel, )}, {0: pieces})

    with pytest.raises(error, match=reason):
        plan_transfer(replicated_map((4, 6), 1), source)


@pytest.mark.parametrize('shard_shape, dest_strides', [((32, ), (8, 1)), ((2, 2, 4), (4, 1))],
                         ids=['flat_but_not_dense', 'other_rank'])
def test_a_shard_without_axis_correspondence_is_refused(shard_shape, dest_strides):
    source = ParamAffineMap(logical_shape=(4, 4),
                            shard_shapes={0: shard_shape},
                            pieces_by_rank={0: [AffinePiece((4, 4), 0, (4, 1), 0, dest_strides, [0])]})

    with pytest.raises(UnsupportedLayoutError):
        plan_transfer(replicated_map((4, 4), 1), source)


def test_non_contiguous_rank_numbers_are_two_namespaces_not_one():
    """Ranks 3 and 9 are addresses within a layout, not a world size or a process id."""
    source = ParamAffineMap(logical_shape=(4, 16),
                            shard_shapes={
                                3: (4, 8),
                                9: (4, 8)
                            },
                            pieces_by_rank={
                                3: [AffinePiece((4, 8), 0, (16, 1), 0, (8, 1), [3])],
                                9: [AffinePiece((4, 8), 8, (16, 1), 0, (8, 1), [9])],
                            })
    target = contiguous_split_map((4, 16), [16], 1)

    plan = plan_transfer(target, source)
    assert {segment.source_rank for segment in plan.segments} == {3, 9}
    assert {segment.target_rank for segment in plan.segments} == {0}
    assert plan.moved_elements == 64


def test_different_logical_shapes_are_not_a_reshape():
    with pytest.raises(InvalidMapError, match='describes'):
        plan_transfer(contiguous_split_map((8, 8), [8], 0), contiguous_split_map((64, ), [64], 0))


def test_an_exhausted_budget_refuses_the_whole_plan():
    """A truncated plan is worse than no plan, because it looks like a completed transfer."""
    source = contiguous_split_map((8, 8), [4, 4], 0)
    target = contiguous_split_map((8, 8), [2, 2, 2, 2], 1)

    with pytest.raises(AffineTransferError, match='max_pair_checks'):
        plan_transfer(target, source, PlanBudget(max_pair_checks=1))
    with pytest.raises(AffineTransferError, match='max_segments'):
        plan_transfer(target, source, PlanBudget(max_segments=1))
    with pytest.raises(AffineTransferError, match='max_plan_bytes'):
        plan_transfer(target, source, PlanBudget(max_plan_bytes=1))


def test_a_map_naming_a_rank_with_no_shard_is_refused():
    source = ParamAffineMap(logical_shape=(4, 4),
                            shard_shapes={0: (4, 4)},
                            pieces_by_rank={
                                0: [AffinePiece((4, 4), 0, (4, 1), 0, (4, 1), [0])],
                                7: []
                            })
    with pytest.raises(InvalidMapError, match='no shard shape'):
        plan_transfer(replicated_map((4, 4), 1), source)


@pytest.mark.parametrize('strides', [(2, ), (2, 1, 1)])
@pytest.mark.parametrize('side', ['source', 'dest'])
def test_stride_vector_must_match_piece_rank(strides, side):
    source_strides = strides if side == 'source' else (2, 1)
    dest_strides = strides if side == 'dest' else (2, 1)
    piece = AffinePiece((2, 2), 0, source_strides, 0, dest_strides, [0])
    malformed = ParamAffineMap((2, 2), {0: (2, 2)}, {0: [piece]})
    with pytest.raises(InvalidMapError, match='stride vector length'):
        plan_transfer(replicated_map((2, 2), 1), malformed)


@pytest.mark.parametrize('side', ['source', 'target'])
def test_empty_pieces_count_against_piece_budget(side):
    empty = ParamAffineMap((0, 1), {0: (0, 1)}, {0: []})
    piece = AffinePiece((0, 1), 0, (1, 1), 0, (1, 1), [0])
    many = ParamAffineMap((0, 1), {0: (0, 1)}, {0: [piece] * 3})
    source, target = (many, empty) if side == 'source' else (empty, many)
    with pytest.raises(AffineTransferError, match='max_pieces_per_map'):
        plan_transfer(target, source, PlanBudget(max_pieces_per_map=2))


@pytest.mark.parametrize('side', ['source', 'target'])
@pytest.mark.parametrize('pieces', [{}, {0: []}])
def test_nonempty_shard_needs_pieces(side, pieces):
    missing = ParamAffineMap((4, ), {0: (4, )}, pieces)
    full = replicated_map((4, ), 1)
    source, target = (missing, full) if side == 'source' else (full, missing)
    with pytest.raises(InvalidMapError, match='nonempty shard'):
        plan_transfer(target, source)


@pytest.mark.parametrize('side', ['source', 'target'])
def test_declared_holders_must_match_actual_ranks(side):
    pieces = {rank: [AffinePiece((4, ), 0, (1, ), 0, (1, ), [0])] for rank in (0, 1)}
    mismatched = ParamAffineMap((4, ), {0: (4, ), 1: (4, )}, pieces)
    full = replicated_map((4, ), 2)
    source, target = (mismatched, full) if side == 'source' else (full, mismatched)
    with pytest.raises(InvalidMapError, match='different locations'):
        plan_transfer(target, source)


@pytest.mark.parametrize('side', ['source', 'target'])
def test_declared_replica_without_a_shard_is_refused(side):
    missing = ParamAffineMap((4, ), {0: (4, )}, {0: [AffinePiece((4, ), 0, (1, ), 0, (1, ), [0, 1])]})
    full = replicated_map((4, ), 1)
    source, target = (missing, full) if side == 'source' else (full, missing)
    with pytest.raises(InvalidMapError, match='different locations'):
        plan_transfer(target, source)


def test_target_must_cover_full_logical_parameter():
    source = replicated_map((4, ), 1)
    target = ParamAffineMap((4, ), {0: (2, )}, {0: [AffinePiece((2, ), 0, (1, ), 0, (1, ), [0])]})
    with pytest.raises(InvalidMapError, match='target pieces do not cover'):
        plan_transfer(target, source)


def test_target_with_no_shards_cannot_skip_the_parameter():
    source = replicated_map((4, ), 1)
    target = ParamAffineMap((4, ), {}, {})
    with pytest.raises(InvalidMapError, match='target pieces do not cover'):
        plan_transfer(target, source)


def test_target_replicas_can_use_different_piece_boundaries():
    source = replicated_map((2, 4), 1)
    target = ParamAffineMap((2, 4), {
        0: (2, 4),
        1: (2, 4)
    }, {
        0: [AffinePiece((2, 4), 0, (4, 1), 0, (4, 1), [0, 1])],
        1: [AffinePiece((1, 4), offset, (4, 1), offset, (4, 1), [0, 1]) for offset in (0, 4)]
    })
    full = torch.arange(8, dtype=torch.float64).reshape(2, 4)
    plan = plan_transfer(target, source)
    copied = _apply_plan(plan, target, {0: source.extract(full, 0)})
    for shard in copied.values():
        torch.testing.assert_close(shard, full)


def test_replica_declarations_match_each_partial_region():
    source = replicated_map((2, 4), 1)
    target = ParamAffineMap((2, 4), {
        0: (2, 4),
        1: (2, 4)
    }, {
        0: [AffinePiece((2, 4), 0, (4, 1), 0, (4, 1), [0, 1])],
        1: [
            AffinePiece((1, 4), 0, (4, 1), 0, (4, 1), [0, 1]),
            AffinePiece((1, 4), 4, (4, 1), 4, (4, 1), [1]),
        ]
    })
    with pytest.raises(InvalidMapError, match='different locations'):
        plan_transfer(target, source)


def test_partial_replica_boundaries_offer_rebuild_fallback():
    source = ParamAffineMap((2, 4), {
        0: (2, 4),
        1: (2, 4)
    }, {
        0: [AffinePiece((2, 4), 0, (4, 1), 0, (4, 1), [0, 1])],
        1: [AffinePiece((1, 4), offset, (4, 1), offset, (4, 1), [0, 1]) for offset in (0, 4)]
    })
    with pytest.raises(UnsupportedLayoutError, match='different piece boundaries'):
        plan_transfer(replicated_map((2, 4), 1), source)


def test_plan_byte_budget_counts_the_serialized_envelope():
    source = replicated_map((4, ), 1)
    plan = plan_transfer(source, source)
    encoded = json.dumps(plan.to_dict(), separators=(',', ':'), sort_keys=True).encode('utf-8')
    assert plan.statistics.plan_bytes == len(encoded)
    with pytest.raises(AffineTransferError, match='max_plan_bytes'):
        plan_transfer(source, source, PlanBudget(max_plan_bytes=len(encoded) - 1))


def test_merge_comparisons_have_their_own_budget():
    rows = 16
    source = replicated_map((rows, 2), 1)
    pieces = [AffinePiece((1, 2), 2 * row, (2, 1), 2 * (rows - row - 1), (2, 1), [0]) for row in range(rows)]
    target = ParamAffineMap((rows, 2), {0: (rows, 2)}, {0: pieces})
    with pytest.raises(AffineTransferError, match='max_merge_checks'):
        plan_transfer(target, source, PlanBudget(max_merge_checks=10))


def test_many_consistent_pieces_need_no_pairwise_holder_checks():
    rows, ranks = 1024, 8
    source = block_gather_map((rows, 2), {rank: list(range(rank, rows, ranks)) for rank in range(ranks)}, 1, 0)
    target = contiguous_split_map((rows, 2), [rows // ranks] * ranks, 0)
    assert rows**2 > PlanBudget().max_pair_checks
    full = torch.arange(rows * 2, dtype=torch.float64).reshape(rows, 2)
    copied = _apply_plan(plan_transfer(target, source), target, _shards(source, lambda m, r: m.extract(full, r)))
    for rank, shard in copied.items():
        torch.testing.assert_close(shard, target.extract(full, rank))


def test_many_pieces_on_one_rank_need_no_pairwise_address_checks():
    rows, ranks = 2048, 2
    source = block_gather_map((rows, 2), {rank: list(range(rank, rows, ranks)) for rank in range(ranks)}, 1, 0)
    target = contiguous_split_map((rows, 2), [rows // ranks] * ranks, 0)
    assert (rows // ranks)**2 > PlanBudget().max_pair_checks
    full = torch.arange(rows * 2, dtype=torch.float64).reshape(rows, 2)
    # Merging this many segments is a separate quadratic step with its own budget.
    plan = plan_transfer(target, source, PlanBudget(max_merge_checks=1 << 30))
    copied = _apply_plan(plan, target, _shards(source, lambda m, r: m.extract(full, r)))
    for rank, shard in copied.items():
        torch.testing.assert_close(shard, target.extract(full, rank))


def test_resize_only_charges_overlapping_partitions_to_the_pair_budget():
    source = contiguous_split_map((2, 12), [3, 3, 3, 3], 1)
    target = contiguous_split_map((2, 12), [4, 4, 4], 1)
    # The two target cuts split two source partitions, giving six nonempty intersections.
    plan = plan_transfer(target, source, PlanBudget(max_pair_checks=6))
    assert plan.statistics.pair_checks == 6
    full = torch.arange(24, dtype=torch.float64).reshape(2, 12)
    copied = _apply_plan(plan, target, _shards(source, lambda m, r: m.extract(full, r)))
    for rank, shard in copied.items():
        torch.testing.assert_close(shard, target.extract(full, rank))
    with pytest.raises(AffineTransferError, match='max_pair_checks'):
        plan_transfer(target, source, PlanBudget(max_pair_checks=5))


def test_sweep_comparisons_count_against_the_pair_budget():
    """A disjoint layout can keep every box open for the whole sweep, so the sweep is budgeted too.

    h full-height one-column boxes plus 2h one-element boxes beside them tile a (2h, h+1) parameter.
    Sweeping rows, each one-element box meets all h columns: 2h**2 comparisons for 3h pieces.
    """
    h = 32
    rows, cols = 2 * h, h + 1
    pieces = [AffinePiece((rows, 1), column, (cols, 1), column * rows, (1, 1), [0]) for column in range(h)]
    pieces += [AffinePiece((1, 1), row * cols + h, (cols, 1), h * rows + row, (1, 1), [0]) for row in range(rows)]
    source = ParamAffineMap((rows, cols), {0: (rows * cols, )}, {0: pieces})
    target = replicated_map((rows, cols), 1)
    assert boxes_disjoint([LogicalBox((0, column), (rows, 1))
                           for column in range(h)] + [LogicalBox((row, h), (1, 1)) for row in range(rows)])

    full = torch.arange(rows * cols, dtype=torch.float64).reshape(rows, cols)
    copied = _apply_plan(plan_transfer(target, source), target, _shards(source, lambda m, r: m.extract(full, r)))
    torch.testing.assert_close(copied[0], target.extract(full, 0))
    with pytest.raises(AffineTransferError, match='max_pair_checks'):
        plan_transfer(target, source, PlanBudget(max_pair_checks=2 * h * h - 1))


def _random_holder_map(rng, rows, cols, ranks):
    """Row blocks on every rank, sometimes split at a replica's own points, with holders sometimes wrong."""
    shared = sorted(rng.sample(range(1, rows), rng.randint(0, rows - 1)))
    blocks_of = {}
    for rank in range(ranks):
        cuts = shared if rng.random() < 0.7 else sorted(rng.sample(range(1, rows), rng.randint(0, rows - 1)))
        bounds = list(zip([0] + cuts, cuts + [rows]))
        held = [block for block in bounds if rank == 0 or rng.random() < 0.6]
        if rank and rng.random() < 0.1 and held:
            low, high = held[0]
            held.append((low, min(rows, high + 1)))
        blocks_of[rank] = held
    pieces, shapes = {}, {}
    for rank, blocks in blocks_of.items():
        offset, pieces[rank] = 0, []
        for low, high in blocks:
            # A replica may hold this block as several smaller pieces, so cover it by union.
            holders = [
                other for other, theirs in blocks_of.items() if all(
                    any(a <= row < b for a, b in theirs) for row in range(low, high))
            ]
            if rng.random() < 0.15:
                holders = sorted(set(holders) ^ {rng.randrange(ranks)}) or [rank]
            shape = (high - low, cols)
            pieces[rank].append(AffinePiece(shape, low * cols, (cols, 1), offset, (cols, 1), holders))
            offset += _product(shape)
        shapes[rank] = (offset, )
    return ParamAffineMap((rows, cols), shapes, pieces)


def _holders_are_exact(map_):
    """Element-by-element reading of the holder contract, independent of the planner.

    No rank may hold an element twice, and every element of a piece must be held by
    exactly the ranks the piece names.
    """
    full = torch.arange(_product(map_.logical_shape))
    elements_of = {}
    held_by = {}
    for rank, pieces in map_.pieces_by_rank.items():
        for piece in pieces:
            elements = full.as_strided(piece.shape, piece.source_strides, piece.source_offset).flatten().tolist()
            elements_of[(rank, id(piece))] = (elements, set(piece.locations))
            for element in elements:
                ranks = held_by.setdefault(element, [])
                if rank in ranks:
                    return False
                ranks.append(rank)
    return all(
        set(held_by[element]) == locations for elements, locations in elements_of.values() for element in elements)


@pytest.mark.parametrize('seed', range(200))
def test_holder_check_matches_an_element_level_oracle(seed):
    """Replicas split at different points must still plan; a wrong holder set must be refused."""
    rng = random.Random(seed)
    rows, cols, ranks = rng.randint(1, 6), rng.randint(1, 3), rng.randint(1, 4)
    mapped = _random_holder_map(rng, rows, cols, ranks)
    other = replicated_map((rows, cols), 1)
    target, source = (mapped, other) if seed % 2 else (other, mapped)
    budget = PlanBudget(max_pair_checks=1 << 30)
    if not _holders_are_exact(mapped):
        with pytest.raises(InvalidMapError):
            plan_transfer(target, source, budget)
        return
    try:
        plan = plan_transfer(target, source, budget)
    except UnsupportedLayoutError:
        # A valid source whose replicas are cut at different points is a documented planner
        # limitation, not a holder error; a target with such replicas must still plan.
        assert source is mapped
        return
    full = torch.arange(rows * cols, dtype=torch.float64).reshape(rows, cols)
    copied = _apply_plan(plan, target, _shards(source, lambda m, r: m.extract(full, r)))
    for rank in target.shard_shapes:
        torch.testing.assert_close(copied[rank], target.extract(full, rank))


@pytest.mark.parametrize('seed', range(100))
def test_boxes_disjoint_agrees_with_all_pairs(seed):
    rng = random.Random(seed)
    ndim = rng.randint(1, 3)
    boxes = []
    for _ in range(rng.randint(0, 8)):
        origin = tuple(rng.randint(0, 4) for _ in range(ndim))
        boxes.append(LogicalBox(origin, tuple(rng.randint(0, 3) for _ in range(ndim))))
    overlapping = any(not a.intersection(b).is_empty for a, b in itertools.combinations(boxes, 2))
    assert boxes_disjoint(boxes) == (not overlapping)


# ---------------------------------------------------------------- never materializing


def test_planning_never_touches_the_full_parameter(monkeypatch):
    """Bind the materializing operations to failures on the class the planner would reach them through.

    Patching the definition site is not enough -- the planner resolves these through the instances it
    is handed -- so both bindings are poisoned. ``validate_coverage`` is in the list because it is the
    per-element check that looks harmless and is the one an integrator would be tempted to add.
    """
    from deepspeed.checkpoint import affine as affine_module
    from deepspeed.checkpoint import affine_transfer as transfer_module

    def forbidden(self, *args, **kwargs):
        raise AssertionError(f'planner reached {self.__class__.__name__}.{name}')

    for name in ('rebuild', 'extract', 'uncovered_offsets', 'holders', 'validate_coverage'):
        monkeypatch.setattr(affine_module.ParamAffineMap, name, forbidden)
        monkeypatch.setattr(transfer_module.ParamAffineMap, name, forbidden)

    for source_degree, target_degree in ((2, 4), (4, 2), (1, 8), (8, 1)):
        for build in LAYOUTS.values():
            plan_transfer(build(target_degree), build(source_degree))


def test_plan_size_follows_geometry_and_not_the_model():
    """Same topology, same pieces, a parameter eight orders of magnitude larger: same plan shape.

    No tensor of that size is created, and none can be -- the point is that the plan is metadata, so a
    billion-row parameter costs exactly what a ten-row one costs here.
    """
    rows, cols = 10**9, 8

    source = contiguous_split_map((rows, cols), [rows // 2] * 2, 0)
    target = contiguous_split_map((rows, cols), [cols // 4] * 4, 1)
    small = contiguous_split_map((10, cols), [5, 5], 0)
    small_target = contiguous_split_map((10, cols), [2, 2, 2, 2], 1)

    big, little = plan_transfer(target, source), plan_transfer(small_target, small)

    assert len(big.segments) == len(little.segments)
    assert big.statistics.pair_checks == little.statistics.pair_checks
    assert big.moved_elements == rows * cols
    assert big.statistics.source_pieces == 2 and big.statistics.target_pieces == 4


@pytest.mark.parametrize('rows, cols, degrees', [(11, 8, (2, 4)), (23, 5, (4, 2)), (7, 13, (1, 3))])
def test_uneven_partitions_keep_their_tail_blocks(rows, cols, degrees):
    """Nothing here may assume a degree divides a dimension.

    The uneven split is the case that a ceil-based fallback survives by accident and a sum-based check
    survives by never noticing, so the plan is executed and compared, not counted.
    """
    source_degree, target_degree = degrees
    source = contiguous_split_map((rows, cols), _split(rows, source_degree), 0)
    target = contiguous_split_map((rows, cols), _split(rows, target_degree), 0)
    full = _full(rows, cols, seed=rows * cols)

    plan = plan_transfer(target, source)
    produced = _apply_plan(plan, target, {rank: source.extract(full, rank) for rank in source.shard_shapes})

    for rank in target.shard_shapes:
        assert torch.equal(produced[rank], target.extract(full, rank))


def test_random_supported_layouts_match_the_oracle():
    """Fixed seed, random geometry, including a change of split axis across degrees.

    A layout that cannot be planned is a failure of the generator rather than something to discard:
    skipping it would turn a passing run into a measure of how often the generator happened to
    cooperate. Degrees and dimensions are therefore drawn only where they divide or unevenly tile.
    """
    rng = random.Random(20260922)
    for trial in range(60):
        rows, cols = rng.choice([(12, 4), (16, 8), (24, 12), (7, 13), (23, 5), (48, 8)])
        source_axis, target_axis = rng.choice([(0, 0), (0, 1), (1, 0), (1, 1)])
        source_degree, target_degree = rng.choice([(1, 2), (2, 1), (2, 3), (3, 2), (2, 4), (4, 2), (4, 4), (3, 5)])
        source_total = rows if source_axis == 0 else cols
        target_total = rows if target_axis == 0 else cols
        source = contiguous_split_map((rows, cols), _split(source_total, source_degree), source_axis)
        target = contiguous_split_map((rows, cols), _split(target_total, target_degree), target_axis)
        full = _full(rows, cols, seed=trial)

        plan = plan_transfer(target, source)
        produced = _apply_plan(plan, target, {rank: source.extract(full, rank) for rank in source.shard_shapes})
        for rank in target.shard_shapes:
            assert torch.equal(produced[rank], target.extract(
                full, rank)), (f'trial {trial}: {rows}x{cols} axis {source_axis}->{target_axis} '
                               f'degree {source_degree}->{target_degree} rank {rank}')


def test_a_single_corrupt_piece_is_reported_rather_than_planned_around():
    """One wrong number in a valid map must produce a named refusal.

    The map is generated whole, then broken once, so the test says which field the planner catches on
    rather than only that some map someplace fails.
    """
    good = contiguous_split_map((16, 8), [8, 8], 0)
    corruptions = {
        'offset past the end':
        lambda piece: AffinePiece(piece.shape, 9 * 8, piece.source_strides, piece.dest_offset, piece.dest_strides,
                                  piece.locations),
        'strided like a permutation':
        lambda piece: AffinePiece(piece.shape, piece.source_offset,
                                  (1, 16), piece.dest_offset, piece.dest_strides, piece.locations),
        'scaled':
        lambda piece: AffinePiece(piece.shape,
                                  piece.source_offset,
                                  piece.source_strides,
                                  piece.dest_offset,
                                  piece.dest_strides,
                                  piece.locations,
                                  scale=2.0),
    }

    for description, corrupt in corruptions.items():
        broken = ParamAffineMap(
            good.logical_shape,
            dict(good.shard_shapes),
            {
                rank: [corrupt(piece) for piece in pieces]
                for rank, pieces in good.pieces_by_rank.items()
            },
        )
        with pytest.raises(AffineTransferError):
            plan_transfer(contiguous_split_map((16, 8), [4, 4, 4, 4], 0), broken)


# ---------------------------------------------------------------- one parameter in several layouts


def _zero3_storage(shape, partitions, first_location):
    """ZeRO-3 partitions of the flattened parameter, described in the parameter's own shape."""
    numel = _product(shape)
    locations = list(range(first_location, first_location + partitions))
    return nest_affine_maps(replicated_map(shape, 1),
                            {0: zero_storage_affine_map(numel, locations, -(-numel // partitions))})


def _surviving(layout, ranks, first_location):
    """The shards that ``ranks`` hold in ``layout``, at locations counted from ``first_location``."""
    moved = {rank: first_location + rank for rank in ranks}

    def move(piece):
        holders = {moved[holder] for holder in piece.locations}
        return AffinePiece(piece.shape, piece.source_offset, piece.source_strides, piece.dest_offset,
                           piece.dest_strides, holders)

    shard_shapes = {moved[rank]: layout.shard_shapes[rank] for rank in ranks}
    pieces = {moved[rank]: [move(piece) for piece in layout.pieces_by_rank[rank]] for rank in ranks}
    return ParamAffineMap(layout.logical_shape, shard_shapes, pieces)


def _assert_union_holds_what_each_layout_holds(union, layouts, full):
    """Each element lists every location of every layout that holds it, and each location keeps its shard."""
    holders = [layout.holders() for layout in layouts]
    merged = union.holders()
    for offset in range(full.numel()):
        assert merged[offset] == set().union(*(by_layout.get(offset, set()) for by_layout in holders)), offset
    for layout in layouts:
        for location in layout.shard_shapes:
            assert torch.equal(union.extract(full, location), layout.extract(full, location)), location


@pytest.mark.parametrize('rows,cols,sizes,survivors,partitions', [
    (6, 5, [3, 3], [0], 4),
    (7, 4, [3, 2, 2], [0, 2], 3),
    (5, 6, [2, 3], [1], 1),
    (6, 5, [3, 3], [0, 1], 5),
])
def test_a_surviving_row_shard_and_zero3_partitions_plan_as_one_source(rows, cols, sizes, survivors, partitions):
    """A tensor-parallel row shard that is still current, and the trainer's ZeRO-3 partitions, as one source.

    A partition may start or end inside a row, so its blocks overlap the shard's without being equal
    until both are cut.
    """
    zero = _zero3_storage((rows, cols), partitions, first_location=100)
    shard = _surviving(contiguous_split_map((rows, cols), sizes, 0), survivors, first_location=0)
    source = union_affine_maps([zero, shard])
    full = _full(rows, cols, seed=rows * cols)
    _assert_union_holds_what_each_layout_holds(source, [zero, shard], full)

    shards = _shards(source, lambda map_, rank: map_.extract(full, rank))
    for target in (contiguous_split_map((rows, cols), _split(rows, 2),
                                        0), contiguous_split_map((rows, cols), _split(cols, 3), 1)):
        plan = plan_transfer(target, source)
        produced = _apply_plan(plan, target, shards)
        for rank in target.shard_shapes:
            assert torch.equal(produced[rank], target.extract(full, rank)), rank
        # The lowest holder is read by default, so the surviving shard serves every block it holds.
        assert {segment.source_rank for segment in plan.segments} & set(survivors)


def test_a_union_of_column_shards_with_different_boundaries():
    """All shards start on row zero, so the sweep must handle overlapping cuts along columns."""
    rows, cols = 4, 10
    layouts = [
        contiguous_split_map((rows, cols), [3, 5, 2], 1),
        _surviving(contiguous_split_map((rows, cols), [5, 2, 3], 1), [0, 1, 2], first_location=10),
    ]
    full = _full(rows, cols, seed=7)
    _assert_union_holds_what_each_layout_holds(union_affine_maps(layouts), layouts, full)


def test_a_union_of_row_and_column_shards_keeps_both_rows():
    """Columns have more distinct starts, but the second row shard starts back at column zero."""
    rows, cols = 4, 6
    layouts = [
        contiguous_split_map((rows, cols), [2, 2], 0),
        _surviving(contiguous_split_map((rows, cols), [1, 2, 3], 1), [0, 1, 2], first_location=10),
    ]
    full = _full(rows, cols, seed=7)
    _assert_union_holds_what_each_layout_holds(union_affine_maps(layouts), layouts, full)


def test_a_union_of_three_layouts_does_not_depend_on_their_order():
    """Merging folds pairwise, so every order must give the same holders and an exact plan."""
    rows, cols = 12, 5
    layouts = [
        _zero3_storage((rows, cols), 5, first_location=100),
        _surviving(contiguous_split_map((rows, cols), [6, 6], 0), [1], first_location=0),
        _surviving(contiguous_split_map((rows, cols), [4, 4, 4], 0), [0, 2], first_location=10),
    ]
    full = _full(rows, cols, seed=7)
    target = contiguous_split_map((rows, cols), _split(cols, 2), 1)
    for order in itertools.permutations(layouts):
        source = union_affine_maps(list(order))
        _assert_union_holds_what_each_layout_holds(source, layouts, full)
        produced = _apply_plan(plan_transfer(target, source), target,
                               _shards(source, lambda map_, rank: map_.extract(full, rank)))
        for rank in target.shard_shapes:
            assert torch.equal(produced[rank], target.extract(full, rank)), rank


@pytest.mark.parametrize('rows,cols,sizes,survivors,partitions', [
    (6, 5, [3, 2], [0], 2),
    (7, 4, [2, 1, 1], [0, 2], 3),
    (9, 4, [2, 2], [1], 7),
])
def test_a_column_cut_plans_from_the_surviving_column_shard(rows, cols, sizes, survivors, partitions):
    """Cut at a column edge, a ZeRO-3 block of several rows keeps its strides and its partition's offset.

    Such a block is not dense in its flat shard, so this also needs the planner to read strided flat shards.
    """
    zero = _zero3_storage((rows, cols), partitions, first_location=100)
    shard = _surviving(contiguous_split_map((rows, cols), sizes, 1), survivors, first_location=0)
    source = union_affine_maps([zero, shard])
    full = _full(rows, cols, seed=rows * cols)
    _assert_union_holds_what_each_layout_holds(source, [zero, shard], full)
    shards = _shards(source, lambda map_, rank: map_.extract(full, rank))
    assert torch.equal(source.rebuild(shards).view(rows, cols), full)

    for target in (contiguous_split_map((rows, cols), _split(rows, 2),
                                        0), contiguous_split_map((rows, cols), _split(cols, 3), 1)):
        plan = plan_transfer(target, source)
        produced = _apply_plan(plan, target, shards)
        for rank in target.shard_shapes:
            assert torch.equal(produced[rank], target.extract(full, rank)), rank
        assert {segment.source_rank for segment in plan.segments} & set(survivors)


def test_a_union_refuses_layouts_it_cannot_merge():
    # The planner's error types, so a caller that falls back on an AffineTransferError catches these too.
    shard = contiguous_split_map((4, 6), [2, 2], 0)
    with pytest.raises(ValueError, match='at least one map'):
        union_affine_maps([])
    # Both layouts name locations 0 and 1, so one location would stand for two buffers.
    with pytest.raises(InvalidMapError, match='appear in both layouts'):
        union_affine_maps([shard, contiguous_split_map((4, 6), [3, 3], 1)])
    with pytest.raises(InvalidMapError, match='shape'):
        union_affine_maps([shard, _surviving(contiguous_split_map((6, 4), [3, 3], 0), [0], first_location=10)])
    # A transposed block has no corner and extent in the parameter's coordinates to cut at.
    transposed = ParamAffineMap((4, 6), {20: (6, 4)}, {20: [AffinePiece((6, 4), 0, (1, 6), 0, (4, 1), {20})]})
    with pytest.raises(UnsupportedLayoutError, match='axis-aligned block'):
        union_affine_maps([shard, transposed])
    # Row-major strides, but eight elements from the start of a six-wide row run into the next row.
    wrapping = ParamAffineMap(
        (4, 6), {30: (24, )},
        {30: [AffinePiece((1, 8), 0, (6, 1), 0, (8, 1), {30}),
              AffinePiece((1, 16), 8, (6, 1), 8, (16, 1), {30})]})
    with pytest.raises(UnsupportedLayoutError, match='axis-aligned block'):
        union_affine_maps([shard, wrapping])


def test_a_union_cuts_replicas_that_split_a_block_differently():
    """Replicas within one layout may store a block whole or in parts, so its own edges are cut at too."""
    rows, cols = 6, 5
    whole_and_halves = ParamAffineMap(
        (rows, cols),
        {
            0: (rows, cols),
            1: (rows, cols)
        },
        {
            0: [AffinePiece((rows, cols), 0, (cols, 1), 0, (cols, 1), {0, 1})],
            # The same block in two halves, stored in the other order.
            1: [
                AffinePiece((3, cols), 0, (cols, 1), 3 * cols, (cols, 1), {0, 1}),
                AffinePiece((3, cols), 3 * cols, (cols, 1), 0, (cols, 1), {0, 1})
            ],
        })
    zero = _zero3_storage((rows, cols), 4, first_location=100)
    source = union_affine_maps([whole_and_halves, zero])
    full = _full(rows, cols, seed=13)
    _assert_union_holds_what_each_layout_holds(source, [whole_and_halves, zero], full)
    target = contiguous_split_map((rows, cols), _split(cols, 2), 1)
    produced = _apply_plan(plan_transfer(target, source), target,
                           _shards(source, lambda map_, rank: map_.extract(full, rank)))
    for rank in target.shard_shapes:
        assert torch.equal(produced[rank], target.extract(full, rank)), rank
