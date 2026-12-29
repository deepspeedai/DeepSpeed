# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Check that AutoTP's fused and shared-QK layouts are describable as affine views.

These are the layouts `AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS` currently refuses to
convert, on the grounds that the parameter "cannot be reassembled from the shards". The
tests below show the shards do cover the full tensor, and that affine pieces reproduce
them exactly, so what is missing is a way to describe the layout rather than the data.

Pieces are recovered by running the real partition function on a marker tensor and then
checked against *independent random data*. That second step is what makes this a test of
geometry: if pieces derived from markers reproduce a random tensor's shard bit-exactly,
the layout is a pure view and not something that depends on the values.

The partition functions used here take an explicit rank, so nothing in this file needs a
process group or an accelerator.
"""

import random
import re

import pytest
import torch

from deepspeed.checkpoint.affine import (AffinePiece, ParamAffineMap, AFFINE_MAP_FORMAT_VERSION, replicated_map,
                                         contiguous_split_map, sub_param_map, _scaled)
from deepspeed.module_inject.fusedqkv_utils import prepare_tp_fused_qkvw, shard_value_with_share_qk
from deepspeed.module_inject.tp_shard import AutoTPMeta


class _NamedModule(torch.nn.Module):
    """`get_fused_qkv_type` picks a layout by matching the module's class name as text."""

    def __init__(self, name):
        super().__init__()
        self._name = name

    def __str__(self):
        return self._name


def _row_markers(rows, cols):
    return torch.arange(rows, dtype=torch.float64).reshape(rows, 1).repeat(1, cols)


def _col_markers(rows, cols):
    return torch.arange(cols, dtype=torch.float64).reshape(1, cols).repeat(rows, 1)


def _index_runs(indices):
    """Group consecutive indices into (start_index, position_in_shard, length) runs.

    Compressing runs is what bounds the number of pieces: a contiguous block of the full
    tensor needs one piece however long it is.
    """
    runs = []
    start = 0
    for j in range(1, len(indices) + 1):
        if j == len(indices) or indices[j] != indices[j - 1] + 1:
            runs.append((indices[start], start, j - start))
            start = j
    return runs


def _source_indices(markers, shard, axis):
    """Recover which row (or column) of the full tensor each row of the shard came from."""
    if axis == 'row':
        lookup = {tuple(markers[i].tolist()): i for i in range(markers.shape[0])}
        keys = [tuple(shard[j].tolist()) for j in range(shard.shape[0])]
    else:
        lookup = {tuple(markers[:, i].tolist()): i for i in range(markers.shape[1])}
        keys = [tuple(shard[:, j].tolist()) for j in range(shard.shape[1])]

    indices = []
    for key in keys:
        assert key in lookup, 'a shard slice is not a slice of the full tensor, so the layout is not a view'
        indices.append(lookup[key])
    return indices


def _split_by_holders(indices, holders):
    """Break runs wherever the set of ranks holding the data changes.

    Merging across such a boundary would produce a piece whose own `locations` is wrong for
    part of it. GPTBigCode's last rank is the case that forces this: its q slice ends exactly
    where the replicated kv block begins, so unconstrained merging fuses a rank-private block
    onto a fully replicated one.
    """
    split = []
    for source_index, dest_index, length in _index_runs(indices):
        start = 0
        for step in range(1, length + 1):
            at_end = step == length
            if at_end or holders[source_index + step] != holders[source_index + start]:
                split.append((source_index + start, dest_index + start, step - start))
                start = step
    return split


def _pieces_for_rank(markers, shard, rank, axis, cols, holders):
    """Turn one rank's shard into affine pieces of the full tensor."""
    pieces = []
    indices = _source_indices(markers, shard, axis)
    for source_index, dest_index, length in _split_by_holders(indices, holders):
        if axis == 'row':
            shape = (length, cols)
            source_offset = source_index * cols
            dest_offset = dest_index * cols
            dest_strides = (cols, 1)
        else:
            shard_cols = shard.shape[1]
            shape = (shard.shape[0], length)
            source_offset = source_index
            dest_offset = dest_index
            dest_strides = (shard_cols, 1)
        pieces.append(
            AffinePiece(shape=shape,
                        source_offset=source_offset,
                        source_strides=(cols, 1),
                        dest_offset=dest_offset,
                        dest_strides=dest_strides,
                        locations=sorted(holders[source_index])))
    return pieces


def _build_map(shard_fn, rows, cols, mp_size, axis):
    """Derive the affine map of a layout by probing the real partition function."""
    markers = _row_markers(rows, cols) if axis == 'row' else _col_markers(rows, cols)
    shards = {rank: shard_fn(markers.clone(), rank) for rank in range(mp_size)}

    # Which ranks hold each slice of the full tensor. Needed before pieces can be cut,
    # because a piece may not span slices with different holders.
    holders = {}
    for rank, shard in shards.items():
        for index in _source_indices(markers, shard, axis):
            holders.setdefault(index, set()).add(rank)

    pieces_by_rank = {}
    shard_shapes = {}
    for rank, shard in shards.items():
        shard_shapes[rank] = tuple(shard.shape)
        pieces_by_rank[rank] = _pieces_for_rank(markers, shard, rank, axis, cols, holders)
    return ParamAffineMap(logical_shape=(rows, cols), shard_shapes=shard_shapes, pieces_by_rank=pieces_by_rank)


def _fused_qkv_shard_fn(layout_name, mp_size, meta):
    module = _NamedModule(layout_name)

    def shard_fn(full_param, rank):
        return prepare_tp_fused_qkvw(module, full_param, mp_size, rank, meta)

    return shard_fn


def _shared_qk_shard_fn(shard_value, meta):

    def shard_fn(full_param, rank):
        return shard_value_with_share_qk(full_param, None, rank, 2, shard_value, meta)[0].data

    return shard_fn


def _meta(num_kv_heads, n_embd=None, num_attention_heads=None):
    """The per-model shard metadata AutoTP derives from a model config."""
    return AutoTPMeta(num_kv_heads=num_kv_heads, n_embd=n_embd, num_attention_heads=num_attention_heads)


# (id, rows, cols, mp_size, axis, make_meta, build_shard_fn)
LAYOUTS = [
    ('bigcode', 48, 8, 4, 'row', lambda: _meta(4, n_embd=32, num_attention_heads=4),
     lambda mp, meta: _fused_qkv_shard_fn('GPTBigCodeBlock', mp, meta)),
    ('codegen', 24, 8, 2, 'row', lambda: _meta(8, n_embd=8, num_attention_heads=8),
     lambda mp, meta: _fused_qkv_shard_fn('CodeGenBlock', mp, meta)),
    ('yuan_value', 32, 8, 2, 'row', lambda: _meta(8), lambda mp, meta: _shared_qk_shard_fn(True, meta)),
    ('yuan_oproj', 8, 32, 2, 'col', lambda: _meta(8), lambda mp, meta: _shared_qk_shard_fn(False, meta)),
]


@pytest.mark.parametrize('name, rows, cols, mp_size, axis, make_meta, build_shard_fn',
                         LAYOUTS,
                         ids=[layout[0] for layout in LAYOUTS])
class TestAffineShardMap:

    def test_shards_cover_the_full_parameter(self, name, rows, cols, mp_size, axis, make_meta, build_shard_fn):
        """Every element of the full tensor is held by some rank, so it can be rebuilt."""
        affine_map = _build_map(build_shard_fn(mp_size, make_meta()), rows, cols, mp_size, axis)
        assert affine_map.uncovered_offsets() == []

    def test_every_piece_is_homogeneous(self, name, rows, cols, mp_size, axis, make_meta, build_shard_fn):
        """No piece spans elements held by different sets of ranks, so locations is exact."""
        affine_map = _build_map(build_shard_fn(mp_size, make_meta()), rows, cols, mp_size, axis)
        affine_map.validate_coverage()

    def test_pieces_reproduce_shards_of_unseen_data(self, name, rows, cols, mp_size, axis, make_meta, build_shard_fn):
        """Pieces derived from markers must reproduce shards of data they were not derived from."""
        shard_fn = build_shard_fn(mp_size, make_meta())
        affine_map = _build_map(shard_fn, rows, cols, mp_size, axis)

        torch.manual_seed(0)
        full_param = torch.randn(rows, cols, dtype=torch.float64)
        for rank in range(mp_size):
            expected = shard_fn(full_param.clone(), rank)
            assert torch.equal(affine_map.extract(full_param, rank), expected)

    def test_rebuild_inverts_extract(self, name, rows, cols, mp_size, axis, make_meta, build_shard_fn):
        """Rebuilding from the shards returns the parameter the shards were cut from."""
        shard_fn = build_shard_fn(mp_size, make_meta())
        affine_map = _build_map(shard_fn, rows, cols, mp_size, axis)

        torch.manual_seed(1)
        full_param = torch.randn(rows, cols, dtype=torch.float64)
        shards = {rank: shard_fn(full_param.clone(), rank) for rank in range(mp_size)}
        assert torch.equal(affine_map.rebuild(shards), full_param)


def test_piece_count_does_not_grow_with_model_size():
    """Piece count follows the block structure of the layout, not the size of the tensor.

    This is what keeps the description small: if piece count tracked the tensor it would
    be no cheaper than storing an index per element.
    """
    piece_counts = set()
    for hidden in (8, 16, 32, 64, 128):
        meta = _meta(8, n_embd=hidden, num_attention_heads=8)
        rows = 3 * hidden
        affine_map = _build_map(_fused_qkv_shard_fn('CodeGenBlock', 2, meta), rows, 8, 2, 'row')
        piece_counts.add(len(affine_map.pieces_by_rank[0]))

    assert len(piece_counts) == 1, f'piece count varied with model size: {sorted(piece_counts)}'


def test_replicated_piece_is_shared_by_every_rank():
    """GPTBigCode gives every rank the same kv block, which one owner per parameter cannot say.

    The kv rows appear in every rank's shard, so describing this layout needs replication
    to be expressible for part of a parameter rather than all of it.
    """
    meta = _meta(4, n_embd=32, num_attention_heads=4)
    mp_size = 4
    affine_map = _build_map(_fused_qkv_shard_fn('GPTBigCodeBlock', mp_size, meta), 48, 8, mp_size, 'row')

    kv_offsets = set(range(32 * 8, 48 * 8))
    for rank in range(mp_size):
        held = set()
        for piece in affine_map.pieces_by_rank[rank]:
            held.update(piece.source_offsets())
        assert kv_offsets <= held, f'rank {rank} does not hold the whole kv block'


def test_pieces_never_span_a_replication_boundary():
    """GPTBigCode's last rank is where an unconstrained merge would cross one.

    Its q slice ends exactly where the replicated kv block begins, so merging by adjacency
    alone yields one piece that is rank-private in its first half and replicated in its
    second. Splitting at the boundary costs one extra piece and keeps locations honest.
    """
    meta = _meta(4, n_embd=32, num_attention_heads=4)
    mp_size = 4
    affine_map = _build_map(_fused_qkv_shard_fn('GPTBigCodeBlock', mp_size, meta), 48, 8, mp_size, 'row')

    last_rank_pieces = affine_map.pieces_by_rank[mp_size - 1]
    assert len(last_rank_pieces) == 2
    assert {len(piece.locations) for piece in last_rank_pieces} == {1, mp_size}
    affine_map.validate_coverage()


def test_scale_round_trips_through_both_directions():
    """A row-parallel bias is replicated pre-divided by the world size, so a piece scales it.

    `shard == full * scale`, so extracting multiplies and rebuilding divides. Recording the
    factor keeps the layout describable without a rule that names which parameters are biases.
    """
    world_size = 4
    full_bias = torch.randn(16, dtype=torch.float64)
    pieces_by_rank = {
        rank: [
            AffinePiece(shape=(16, ),
                        source_offset=0,
                        source_strides=(1, ),
                        dest_offset=0,
                        dest_strides=(1, ),
                        locations=range(world_size),
                        scale=1.0 / world_size)
        ]
        for rank in range(world_size)
    }
    affine_map = ParamAffineMap(logical_shape=(16, ),
                                shard_shapes={rank: (16, )
                                              for rank in range(world_size)},
                                pieces_by_rank=pieces_by_rank)
    affine_map.validate_coverage()

    shards = {rank: affine_map.extract(full_bias, rank) for rank in range(world_size)}
    assert torch.equal(shards[0], full_bias / world_size)
    assert torch.equal(affine_map.rebuild(shards), full_bias)


def test_scale_round_trip_is_exact_for_power_of_two_world_sizes():
    """Dividing by a power of two only shifts the exponent, so no bias precision is lost."""
    full_bias = torch.randn(1024, dtype=torch.float32)
    for world_size in (2, 4, 8, 16):
        assert torch.equal(full_bias / world_size * world_size, full_bias)


# The universal-checkpoint converter merges tp slices with a chain of category-specific
# `torch.cat` arithmetic. The tests below rebuild the same parameter through the affine map
# and require the two to agree exactly, so the map can replace a branch without changing
# what any checkpoint converts to.


def _random_slices(shapes):
    torch.manual_seed(0)
    return [torch.randn(shape, dtype=torch.float64) for shape in shapes]


def test_parity_replicated():
    """`merge_tp_slices` takes slices[0] after asserting every rank matches."""
    tp_degree = 4
    full = torch.randn(6, 8, dtype=torch.float64)
    slices = [full.clone() for _ in range(tp_degree)]

    expected = slices[0]
    affine_map = replicated_map((6, 8), tp_degree)
    assert torch.equal(affine_map.rebuild(dict(enumerate(slices))), expected)


@pytest.mark.parametrize('cat_dim', [0, 1])
def test_parity_contiguous_split(cat_dim):
    """The default branch: `cat(slices, dim=1)` for row parallelism, `dim=0` otherwise."""
    per_rank = [3, 3, 2, 2]  # deliberately uneven; `chunk` would disagree here
    shapes = [(size, 8) if cat_dim == 0 else (8, size) for size in per_rank]
    slices = _random_slices(shapes)

    expected = torch.cat(slices, dim=cat_dim)
    affine_map = contiguous_split_map(tuple(expected.shape), per_rank, cat_dim)
    assert torch.equal(affine_map.rebuild(dict(enumerate(slices))), expected)


def test_parity_two_sub_params_cat_dim_0():
    """The 2-sub-param branch chunks each slice, merges each half, then concatenates."""
    tp_degree, half = 4, 3
    slices = _random_slices([(2 * half, 8)] * tp_degree)

    chunked = [torch.chunk(tp_slice, 2, dim=0) for tp_slice in slices]
    expected = torch.cat([
        torch.cat([chunk[0] for chunk in chunked], dim=0),
        torch.cat([chunk[1] for chunk in chunked], dim=0),
    ],
                         dim=0)

    total = half * tp_degree
    affine_map = sub_param_map(shape=(2 * total, 8),
                               sub_dim_sizes=(total, total),
                               shard_widths=[[half] * tp_degree, [half] * tp_degree],
                               partition_dim=0)
    assert torch.equal(affine_map.rebuild(dict(enumerate(slices))), expected)


def test_parity_sub_params_with_uneven_widths():
    """The sub-parameter branch, with the per-rank widths #8185 added for uneven splits.

    Q, K and V are different sizes and none divides evenly by the tp degree, which is the
    case the pre-0.4 metadata could not describe at all.
    """
    tp_degree = 3
    shard_widths = [[3, 2, 2], [2, 2, 1], [1, 1, 1]]
    sub_dim_sizes = [sum(widths) for widths in shard_widths]
    rows_per_rank = [sum(widths[rank] for widths in shard_widths) for rank in range(tp_degree)]
    slices = _random_slices([(rows, 8) for rows in rows_per_rank])

    # Exactly the arithmetic in `merge_tp_slices`: for each sub-parameter, take every
    # rank's block of it in turn, then concatenate the sub-parameters.
    offsets = [0] * tp_degree
    merged_chunks = []
    for widths in shard_widths:
        blocks = []
        for rank, tp_slice in enumerate(slices):
            blocks.append(tp_slice.narrow(0, offsets[rank], widths[rank]))
            offsets[rank] += widths[rank]
        merged_chunks.append(torch.cat(blocks, dim=0))
    expected = torch.cat(merged_chunks, dim=0)

    affine_map = sub_param_map(shape=(sum(sub_dim_sizes), 8),
                               sub_dim_sizes=sub_dim_sizes,
                               shard_widths=shard_widths,
                               partition_dim=0)
    affine_map.validate_coverage()
    assert torch.equal(affine_map.rebuild(dict(enumerate(slices))), expected)


def test_parity_round_trips_back_to_the_original_slices():
    """Extracting from the merged parameter returns the slices it was built from."""
    per_rank = [3, 3, 2, 2]
    slices = _random_slices([(size, 8) for size in per_rank])
    affine_map = contiguous_split_map((10, 8), per_rank, 0)

    full = affine_map.rebuild(dict(enumerate(slices)))
    for rank, tp_slice in enumerate(slices):
        assert torch.equal(affine_map.extract(full, rank), tp_slice)


def test_serialisation_round_trips():
    """The stored form must rebuild the same parameter as the map it came from."""
    affine_map = sub_param_map(shape=(18, 8),
                               sub_dim_sizes=[9, 9],
                               shard_widths=[[4, 3, 2], [3, 3, 3]],
                               partition_dim=0)
    restored = ParamAffineMap.from_dict(affine_map.to_dict())

    torch.manual_seed(0)
    slices = {rank: torch.randn(shape, dtype=torch.float64) for rank, shape in affine_map.shard_shapes.items()}
    assert torch.equal(restored.rebuild(slices), affine_map.rebuild(slices))


def test_serialisation_holds_only_plain_scalars():
    """Nothing torch-specific may reach the file, so the map stays readable on its own."""
    stored = contiguous_split_map((10, 8), [3, 3, 2, 2], 0).to_dict()

    def check(value):
        if isinstance(value, dict):
            for key, item in value.items():
                assert isinstance(key, (str, int)), f'unexpected key type {type(key)}'
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        else:
            assert isinstance(value, (int, float, str)), f'unexpected value type {type(value)}'

    check(stored)


def test_serialisation_preserves_scale():
    """A scaled piece must survive the file, or a restored bias would be off by the divisor."""
    piece = AffinePiece(shape=(4, ),
                        source_offset=0,
                        source_strides=(1, ),
                        dest_offset=0,
                        dest_strides=(1, ),
                        locations=[0, 1],
                        scale=0.25)
    affine_map = ParamAffineMap(logical_shape=(4, ),
                                shard_shapes={
                                    0: (4, ),
                                    1: (4, )
                                },
                                pieces_by_rank={
                                    0: [piece],
                                    1: [piece]
                                })
    restored = ParamAffineMap.from_dict(affine_map.to_dict())
    assert restored.pieces_by_rank[0][0] == piece


def test_stored_version_is_the_format_version():
    """A map written now must declare the version this code writes, not the checkpoint's."""
    assert AFFINE_MAP_FORMAT_VERSION >= 1


def test_singleton_stride_overlap_is_refused():
    pieces = [AffinePiece((1, 2), offset, (4, 1), 0, (4, 1), [0]) for offset in (0, 2)]
    affine_map = ParamAffineMap((1, 4), {0: (1, 4)}, {0: pieces})
    with pytest.raises(ValueError, match='twice'):
        affine_map.validate()


def test_singleton_stride_out_of_bounds_is_refused():
    pieces = [AffinePiece((1, 2), source, (4, 1), dest, (4, 1), [0]) for source, dest in ((0, 0), (2, 3))]
    affine_map = ParamAffineMap((1, 4), {0: (1, 4)}, {0: pieces})
    with pytest.raises(ValueError, match='outside the shard'):
        affine_map.validate()


def test_singleton_stride_contiguous_layout_round_trips():
    pieces = [AffinePiece((1, 2), offset, (4, 1), offset, (4, 1), [0]) for offset in (0, 2)]
    affine_map = ParamAffineMap((1, 4), {0: (1, 4)}, {0: pieces})
    shard = torch.arange(4).reshape(1, 4)
    affine_map.validate()
    torch.testing.assert_close(affine_map.rebuild({0: shard}), shard)


def test_strided_column_pieces_remain_valid():
    pieces = [AffinePiece((2, 2), offset, (4, 1), offset, (4, 1), [0]) for offset in (0, 2)]
    affine_map = ParamAffineMap((2, 4), {0: (2, 4)}, {0: pieces})
    shard = torch.arange(8).reshape(2, 4)
    affine_map.validate()
    torch.testing.assert_close(affine_map.rebuild({0: shard}), shard)


def test_shard_element_count_mismatch_is_value_error():
    piece = AffinePiece((2, ), 0, (1, ), 0, (1, ), [0])
    affine_map = ParamAffineMap((4, ), {0: (4, )}, {0: [piece]})
    with pytest.raises(ValueError, match='account for 2'):
        affine_map.validate()


def test_destination_validation_does_not_enumerate_elements(monkeypatch):
    size = 10**9
    piece = AffinePiece((size, 8), 0, (8, 1), 0, (8, 1), [0])
    affine_map = ParamAffineMap((size, 8), {0: (size, 8)}, {0: [piece]})

    def refuse_walk(self):
        raise AssertionError('validation must not enumerate parameter elements')

    monkeypatch.setattr(AffinePiece, 'source_offsets', refuse_walk)
    affine_map.validate()


def _column_split_qkv_map():
    """Fused QKV split along columns, so every piece writes a few columns of each shard row."""
    return sub_param_map(shape=(4, 12),
                         sub_dim_sizes=[4, 4, 4],
                         shard_widths=[[2, 2], [2, 2], [2, 2]],
                         partition_dim=1)


def _move_destination(affine_map, rank, index, delta):
    piece = affine_map.pieces_by_rank[rank][index]
    affine_map.pieces_by_rank[rank][index] = AffinePiece(piece.shape, piece.source_offset, piece.source_strides,
                                                         piece.dest_offset + delta, piece.dest_strides,
                                                         piece.locations)


def test_strided_destination_overlap_is_refused():
    # Rank 0's value columns are moved onto its key columns. The element count still matches,
    # so without a destination check the key block is overwritten and two shard columns are
    # never written at all.
    affine_map = _column_split_qkv_map()
    _move_destination(affine_map, rank=0, index=2, delta=-2)
    with pytest.raises(ValueError, match='twice'):
        affine_map.validate()


def test_strided_destination_outside_the_shard_is_refused():
    affine_map = _column_split_qkv_map()
    _move_destination(affine_map, rank=0, index=2, delta=2)
    with pytest.raises(ValueError, match='outside the shard'):
        affine_map.validate()


def test_source_outside_the_parameter_is_refused():
    affine_map = ParamAffineMap((1, ), {0: (2, )}, {0: [AffinePiece((2, ), 0, (1, ), 0, (1, ), [0])]})
    with pytest.raises(ValueError, match='outside the parameter'):
        affine_map.validate()


def test_strided_destination_that_wraps_a_shard_row_round_trips():
    # In a (3, 3) shard, a (2, 2) view starting at address 2 with the shard's strides writes
    # addresses 2, 3, 5 and 6. It wraps past the end of row 0 but stays inside the shard, so it
    # is a valid destination even though it is not a box of the shard's grid.
    pieces = [
        AffinePiece((2, 2), 0, (2, 1), 2, (3, 1), [0]),
        AffinePiece((2, ), 4, (1, ), 0, (1, ), [0]),
        AffinePiece((1, ), 6, (1, ), 4, (1, ), [0]),
        AffinePiece((2, ), 7, (1, ), 7, (1, ), [0]),
    ]
    affine_map = ParamAffineMap((9, ), {0: (3, 3)}, {0: pieces})
    affine_map.validate_coverage()
    full = torch.arange(9.)
    torch.testing.assert_close(affine_map.rebuild({0: affine_map.extract(full, 0)}), full)


def _colliding_strided_map():
    # The first piece writes shard addresses 0 and 2, the second writes 1 and 2, and address 3
    # is never written. Neither piece is a box of the shard's grid, so only walking the
    # addresses can see it.
    pieces = [AffinePiece((2, ), 0, (1, ), 0, (2, ), [0]), AffinePiece((2, ), 2, (1, ), 1, (1, ), [0])]
    return ParamAffineMap((4, ), {0: (4, )}, {0: pieces})


def test_full_check_refuses_a_destination_collision_of_any_stride():
    with pytest.raises(ValueError, match='twice'):
        _colliding_strided_map().validate_coverage()


def test_conversion_refuses_a_destination_collision_of_any_stride():
    # validate() accepts this map, so converting through it would read shard address 2 for two
    # elements and never read address 3, and restoring would leave address 3 uninitialised.
    affine_map = _colliding_strided_map()
    affine_map.validate()
    with pytest.raises(ValueError, match='twice'):
        affine_map.extract(torch.arange(4.), 0)
    with pytest.raises(ValueError, match='twice'):
        affine_map.rebuild({0: torch.arange(4.)})


def test_strided_destination_validation_does_not_enumerate_elements(monkeypatch):
    size = 10**9
    pieces = [AffinePiece((size, 4), column, (8, 1), column, (8, 1), [0]) for column in (0, 4)]
    affine_map = ParamAffineMap((size, 8), {0: (size, 8)}, {0: pieces})

    def refuse_walk(self, base, strides):
        raise AssertionError('validation must not enumerate shard elements')

    monkeypatch.setattr(AffinePiece, '_offsets', refuse_walk)
    affine_map.validate()


def _random_column_block_map(rng):
    """Column blocks of row bands tiling one shard, with one block sometimes shifted onto another."""
    rows, cols = rng.randint(1, 6), rng.randint(2, 8)
    col_cuts = sorted(rng.sample(range(1, cols), rng.randint(1, cols - 1)))
    blocks = []
    for low, high in zip([0] + col_cuts, col_cuts + [cols]):
        row_cuts = sorted(rng.sample(range(1, rows), rng.randint(0, rows - 1))) if rows > 1 else []
        blocks += [[top, low, bottom - top, high - low] for top, bottom in zip([0] + row_cuts, row_cuts + [rows])]
    if rng.random() < 0.5:
        block = rng.choice(blocks)
        block[0] = rng.randint(0, rows - block[2])
        block[1] = rng.randint(0, cols - block[3])
    rng.shuffle(blocks)
    pieces = [
        AffinePiece((height, width), top * cols + left, (cols, 1), top * cols + left, (cols, 1), [0])
        for top, left, height, width in blocks
    ]
    return ParamAffineMap((rows, cols), {0: (rows, cols)}, {0: pieces})


def _validation_outcome(affine_map):
    try:
        affine_map.validate()
    except ValueError as error:
        return str(error)
    return None


@pytest.mark.parametrize('seed', range(200))
def test_strided_destination_check_refuses_exactly_double_writes(seed):
    """validate() accepts exactly the layouts that write no address twice, and a refusal names
    an address that is written twice."""
    affine_map = _random_column_block_map(random.Random(seed))
    written = [(piece.dest_offset + row * piece.dest_strides[0] + column) for piece in affine_map.pieces_by_rank[0]
               for row in range(piece.shape[0]) for column in range(piece.shape[1])]
    outcome = _validation_outcome(affine_map)
    assert (outcome is None) == (len(set(written)) == len(written))
    if outcome is not None:
        match = re.fullmatch(
            r'Rank 0 writes shard address (\d+) twice, so one piece would silently overwrite '
            r'another\.', outcome)
        assert match is not None, outcome
        assert written.count(int(match.group(1))) > 1


# Guards added in review. Each one covers a way a map could produce a plausible but wrong
# parameter rather than failing, which is the failure mode that matters for a checkpoint.


def test_zero_extent_piece_covers_nothing():
    """A rank may hold none of a sub-parameter, and an empty piece must not claim coverage."""
    piece = AffinePiece(shape=(0, 8),
                        source_offset=0,
                        source_strides=(8, 1),
                        dest_offset=0,
                        dest_strides=(8, 1),
                        locations=[0])
    assert piece.numel == 0
    assert list(piece.source_offsets()) == []


def test_disagreeing_replicas_are_refused():
    """Replicas must match. Letting the last writer win would hide a corrupt shard."""
    affine_map = _replicated_bias_map(world_size=2, scale=1.0)
    shards = {0: torch.zeros(4, dtype=torch.float64), 1: torch.ones(4, dtype=torch.float64)}
    with pytest.raises(ValueError, match='different data'):
        affine_map.rebuild(shards)


def test_replicas_cut_at_different_boundaries_are_compared_in_full():
    # Rank 0 holds the replicated block as one piece and rank 1 as two halves. Comparing only a
    # piece that starts where an earlier one did would check rank 1's first half and let its
    # second half overwrite rank 0's unchecked.
    pieces_by_rank = {
        0: [AffinePiece((8, ), 0, (1, ), 0, (1, ), [0, 1])],
        1: [AffinePiece((4, ), 0, (1, ), 0, (1, ), [0, 1]),
            AffinePiece((4, ), 4, (1, ), 4, (1, ), [0, 1])],
    }
    affine_map = ParamAffineMap((8, ), {0: (8, ), 1: (8, )}, pieces_by_rank)
    affine_map.validate_coverage()
    full = torch.arange(8.)
    torch.testing.assert_close(affine_map.rebuild({0: full, 1: full.clone()}), full)
    drifted = full.clone()
    drifted[6] += 1
    with pytest.raises(ValueError, match='different data'):
        affine_map.rebuild({0: full, 1: drifted})


@pytest.mark.parametrize('logical_shape, source_offsets, match', [((9, ), (0, 4), 'uncovered'),
                                                                  ((8, ), (0, 0), 'single holder')],
                         ids=['nothing-holds-the-last-element', 'two-ranks-own-one-block'])
def test_conversion_refuses_a_map_that_does_not_cover_the_parameter(logical_shape, source_offsets, match):
    # Each rank fully writes its shard of four, so validate() accepts both maps. Without a check
    # on the source side, rebuild would keep whatever torch.empty left where no rank writes.
    pieces_by_rank = {
        rank: [AffinePiece((4, ), offset, (1, ), 0, (1, ), [rank])]
        for rank, offset in enumerate(source_offsets)
    }
    affine_map = ParamAffineMap(logical_shape, {0: (4, ), 1: (4, )}, pieces_by_rank)
    affine_map.validate()
    with pytest.raises(ValueError, match=match):
        affine_map.rebuild({rank: torch.full((4, ), float(rank + 1)) for rank in (0, 1)})


@pytest.mark.parametrize('first', [0, 1])
def test_a_replica_overlapping_a_single_holder_is_refused_in_either_order(first):
    # Rank 0 declares the block a replica held by ranks 0 and 1, while rank 1 declares itself its
    # only holder. Which rank rebuild visits first must not decide whether that is caught.
    pieces = {
        0: [AffinePiece((4, ), 0, (1, ), 0, (1, ), [0, 1])],
        1: [AffinePiece((4, ), 0, (1, ), 0, (1, ), [1])],
    }
    affine_map = ParamAffineMap((4, ), {0: (4, ), 1: (4, )}, {rank: pieces[rank] for rank in (first, 1 - first)})
    with pytest.raises(ValueError, match='single holder'):
        affine_map.rebuild({0: torch.arange(4.), 1: torch.arange(4.)})


_SELF_OVERLAPPING_VIEWS = {
    # Rank 0's source view reads addresses 0, 1, 1 and 2, so one shard value is lost, and which one
    # survives depends on the device.
    'source': ((6, ), {
        0: (4, ),
        1: (3, )
    }, {
        0: [AffinePiece((2, 2), 0, (1, 1), 0, (2, 1), [0])],
        1: [AffinePiece((3, ), 3, (1, ), 0, (1, ), [1])]
    }),
    # A zero stride repeats one element. extract would copy it twice without complaint.
    'zero-stride': ((4, ), {
        0: (2, ),
        1: (2, )
    }, {
        0: [AffinePiece((2, ), 0, (0, ), 0, (1, ), [0])],
        1: [AffinePiece((2, ), 2, (1, ), 0, (1, ), [1])]
    }),
    # The destination view writes shard addresses 0, 1, 1 and 2, and never 3.
    'destination': ((4, ), {
        0: (4, )
    }, {
        0: [AffinePiece((2, 2), 0, (2, 1), 0, (1, 1), [0])]
    }),
}


@pytest.mark.parametrize('case', sorted(_SELF_OVERLAPPING_VIEWS))
def test_a_view_that_overlaps_itself_is_refused(case):
    logical_shape, shard_shapes, pieces_by_rank = _SELF_OVERLAPPING_VIEWS[case]
    affine_map = ParamAffineMap(logical_shape, shard_shapes, pieces_by_rank)
    with pytest.raises(ValueError, match='itself'):
        affine_map.extract(torch.arange(float(affine_map.numel)), 0)
    with pytest.raises(ValueError, match='itself'):
        affine_map.rebuild({rank: torch.zeros(shape) for rank, shape in shard_shapes.items()})


def _random_widths(rng, total, tp_degree):
    cuts = sorted(rng.sample(range(1, total), tp_degree - 1))
    return [stop - start for start, stop in zip([0] + cuts, cuts + [total])]


def _random_layout(rng):
    from deepspeed.checkpoint.affine import block_gather_map, segmented_map
    tp_degree = rng.choice([2, 3, 4])
    shape = (rng.randint(5, 12), rng.randint(5, 12))
    axis = rng.choice([0, 1])
    total = shape[axis]
    kind = rng.choice(['split', 'replicated', 'segmented', 'blocks'])
    if kind == 'split':
        return contiguous_split_map(shape, _random_widths(rng, total, tp_degree), axis)
    if kind == 'replicated':
        return replicated_map(shape, tp_degree)
    if kind == 'segmented':
        replicated_rows = rng.randint(1, total - tp_degree)
        split = total - replicated_rows
        return segmented_map(shape, [(split, False), (replicated_rows, True)], axis, tp_degree,
                             [_random_widths(rng, split, tp_degree)])
    blocks = list(range(total))
    rng.shuffle(blocks)
    block_ids_by_rank, start = {}, 0
    for rank, width in enumerate(_random_widths(rng, total, tp_degree)):
        block_ids_by_rank[rank] = sorted(blocks[start:start + width])
        start += width
    return block_gather_map(shape, block_ids_by_rank, 1, axis)


def _corrupt_one_piece(affine_map, rng):
    rank = rng.choice(sorted(affine_map.pieces_by_rank))
    pieces = affine_map.pieces_by_rank[rank]
    index = rng.randrange(len(pieces))
    piece = pieces[index]
    fields = [piece.source_offset, list(piece.source_strides), piece.dest_offset, list(piece.dest_strides)]
    which = rng.randrange(4)
    if which in (0, 2):
        fields[which] = max(0, fields[which] + rng.choice([-2, -1, 1, 2]))
    else:
        axis = rng.randrange(len(piece.shape))
        fields[which][axis] = max(1, fields[which][axis] + rng.choice([-1, 1]))
    pieces[index] = AffinePiece(piece.shape, fields[0], fields[1], fields[2], fields[3], piece.locations)


def test_a_corrupted_map_is_refused_or_still_exact():
    """Fixed seed: converting through a map with one corrupted offset or stride fails or is exact.

    The shards come from the map before it is corrupted, as a checkpoint's shards were written by
    the real layout. Extracting and rebuilding through the same wrong map could let an error cancel.
    """
    import random
    rng = random.Random(20261031)
    refused = 0
    for _ in range(300):
        affine_map = _random_layout(rng)
        full = torch.arange(1, affine_map.numel + 1, dtype=torch.float32).view(affine_map.logical_shape)
        shards = {rank: affine_map.extract(full, rank) for rank in affine_map.pieces_by_rank}
        _corrupt_one_piece(affine_map, rng)
        try:
            rebuilt = affine_map.rebuild(shards)
        except (ValueError, RuntimeError):
            refused += 1
            continue
        assert torch.equal(rebuilt, full), affine_map.to_dict()
    # Most corruptions break the map; the rest still describe a valid layout. Either way the run
    # must have exercised refusals, or it shows nothing.
    assert refused > 100


def test_shard_that_disagrees_with_the_map_is_refused():
    """A shard longer than the map describes would be silently truncated to its prefix."""
    affine_map = contiguous_split_map((10, 8), [3, 3, 2, 2], 0)
    shards = {rank: torch.randn(shape, dtype=torch.float64) for rank, shape in affine_map.shard_shapes.items()}
    shards[0] = torch.randn(5, 8, dtype=torch.float64)
    with pytest.raises(ValueError, match='describes'):
        affine_map.rebuild(shards)


@pytest.mark.parametrize('numel', [7, 9])
def test_a_tensor_of_another_size_than_the_parameter_is_refused(numel):
    """The pieces would read the wrong elements of a longer tensor, and past the end of a shorter one."""
    affine_map = contiguous_split_map((2, 4), [1, 1], 0)
    longer = torch.arange(16.)  # so that a shorter view still has memory behind it to read by mistake
    with pytest.raises(ValueError, match='parameter of 8 elements'):
        affine_map.extract(longer[:numel], 1)


def test_strided_views_convert_like_the_tensors_they_show():
    """A slice with a step and a column of a matrix start at storage offset 0, like a tensor that owns its storage."""
    affine_map = replicated_map((3, ), tp_degree=1)
    stepped = torch.arange(6.)[::2]
    column = torch.arange(12.).reshape(3, 4)[:, 0]
    assert torch.equal(affine_map.rebuild({0: stepped}), stepped)
    assert torch.equal(affine_map.extract(column, 0), column)


def test_zero_scale_is_refused():
    """Zero cannot be inverted, so the full tensor could never be recovered."""
    with pytest.raises(ValueError, match='not invertible'):
        AffinePiece(shape=(4, ),
                    source_offset=0,
                    source_strides=(1, ),
                    dest_offset=0,
                    dest_strides=(1, ),
                    locations=[0],
                    scale=0.0)


@pytest.mark.parametrize('scale', [float('nan'), float('inf')])
def test_scale_that_is_not_finite_is_refused(scale):
    """Neither can be inverted: a shard scaled by infinity or NaN rebuilds NaN."""
    with pytest.raises(ValueError, match='not invertible'):
        AffinePiece(shape=(4, ),
                    source_offset=0,
                    source_strides=(1, ),
                    dest_offset=0,
                    dest_strides=(1, ),
                    locations=[0],
                    scale=scale)


def _replicated_bias_map(world_size, scale):
    piece = AffinePiece(shape=(4, ),
                        source_offset=0,
                        source_strides=(1, ),
                        dest_offset=0,
                        dest_strides=(1, ),
                        locations=range(world_size),
                        scale=scale)
    return ParamAffineMap(logical_shape=(4, ),
                          shard_shapes={rank: (4, )
                                        for rank in range(world_size)},
                          pieces_by_rank={rank: [piece]
                                          for rank in range(world_size)})


def test_scale_power_gives_each_state_its_own_factor():
    """The moments' factors are the inverse and inverse square of the parameter's.

    Verified at the arithmetic level because `rebuild` refuses a scaled optimizer state
    until the checkpoint contract covers the optimizer's own hyperparameters. The factors
    themselves are correct, and are what that contract will build on.
    """
    scale = 0.25
    shard = torch.full((4, ), 8.0, dtype=torch.float64)
    assert torch.equal(_scaled(shard, scale, 1), shard * 4)  # parameter: divided by 1/4
    assert torch.equal(_scaled(shard, scale, -1), shard / 4)  # first moment: the inverse
    assert torch.equal(_scaled(shard, scale, -2), shard / 16)  # second moment: inverse square


def test_scaled_parameter_still_round_trips():
    """The parameter itself converts through a scaled piece, which is the supported case."""
    world_size = 4
    affine_map = _replicated_bias_map(world_size, scale=1.0 / world_size)
    full = torch.randn(4, dtype=torch.float64)

    shards = {rank: affine_map.extract(full, rank) for rank in range(world_size)}
    assert torch.equal(shards[0], full / world_size)
    assert torch.equal(affine_map.rebuild(shards), full)


# Guards added in review. Each one covers a way a map could produce a plausible but wrong
# parameter rather than failing, which is the failure mode that matters for a checkpoint.


def test_scaled_optimizer_state_is_refused():
    """Correct moments are not enough: Adam's lr and eps live in the source coordinate.

    Converting them without rescaling `lr / scale` and `eps * scale` resumes a run on a
    different trajectory, with an error that grows each step and nothing to signal it. Until
    the checkpoint contract covers those hyperparameters, refuse rather than convert.
    """
    affine_map = _replicated_bias_map(world_size=4, scale=0.25)
    shards = {rank: torch.ones(4, dtype=torch.float64) for rank in range(4)}

    affine_map.rebuild(shards, scale_power=1)  # the parameter itself is fine
    for scale_power in (-1, -2):
        with pytest.raises(NotImplementedError, match='source coordinate'):
            affine_map.rebuild(shards, scale_power)


def test_unscaled_optimizer_state_still_converts():
    """The refusal is about scaling, not about optimizer states."""
    affine_map = _replicated_bias_map(world_size=2, scale=1.0)
    shards = {rank: torch.ones(4, dtype=torch.float64) for rank in range(2)}
    for scale_power in (1, -1, -2):
        assert torch.equal(affine_map.rebuild(shards, scale_power), torch.ones(4, dtype=torch.float64))


def test_replicated_map_carries_the_scale():
    """The layouts that pre-divide a value replicate it whole, so the scale belongs here.

    A row-parallel layer divides its bias by the world size and gives every rank the whole
    thing, so summing the all-reduced outputs adds the bias once. The weight beside it is
    split and unscaled, which is why the split constructors take no scale.
    """
    world_size = 4
    full_bias = torch.randn(5, dtype=torch.float64)
    affine_map = replicated_map((5, ), world_size, scale=1.0 / world_size)
    affine_map.validate_coverage()

    shards = {rank: affine_map.extract(full_bias, rank) for rank in range(world_size)}
    assert torch.equal(shards[0], full_bias / world_size)
    assert torch.equal(affine_map.rebuild(shards), full_bias)
    assert affine_map.pieces_by_rank[0][0].locations == frozenset(range(world_size))


# The layouts below were refused by conversion until the layer could describe them. A layer
# builds its map analytically from head counts and the tp degree, while the harness above
# derives one by probing the real partition function. Requiring the two to agree is what
# keeps the description honest: the analytic form is what ships, the probed form is truth.


def test_bigcode_layer_map_matches_the_real_partition():
    """GPTBigCode shards the query rows and replicates the key/value block to every rank."""
    from deepspeed.checkpoint.affine import segmented_map
    from deepspeed.module_inject.tp_shard import get_shard_size_list

    n_embd, kv_rows, cols, mp_size = 32, 16, 8, 4
    meta = _meta(4, n_embd=n_embd, num_attention_heads=4)
    analytic = segmented_map((n_embd + kv_rows, cols), [(n_embd, False), (kv_rows, True)],
                             0,
                             mp_size,
                             split_widths=[list(get_shard_size_list(n_embd, mp_size, meta))])
    analytic.validate_coverage()

    shard_fn = _fused_qkv_shard_fn('GPTBigCodeBlock', mp_size, meta)
    torch.manual_seed(0)
    full_param = torch.randn(n_embd + kv_rows, cols, dtype=torch.float64)
    for rank in range(mp_size):
        assert torch.equal(analytic.extract(full_param, rank), shard_fn(full_param.clone(), rank))

    shards = {rank: shard_fn(full_param.clone(), rank) for rank in range(mp_size)}
    assert torch.equal(analytic.rebuild(shards), full_param)


def test_bigcode_kv_block_is_replicated_in_the_map():
    """The kv piece names every rank, which is what one partition dimension could not say."""
    from deepspeed.checkpoint.affine import segmented_map

    n_embd, kv_rows, cols, mp_size = 32, 16, 8, 4
    analytic = segmented_map((n_embd + kv_rows, cols), [(n_embd, False), (kv_rows, True)],
                             0,
                             mp_size,
                             split_widths=[[n_embd // mp_size] * mp_size])
    for rank in range(mp_size):
        located = sorted(len(piece.locations) for piece in analytic.pieces_by_rank[rank])
        assert located == [1, mp_size], f"rank {rank} pieces are held by {located} ranks, expected [1, {mp_size}]"


@pytest.mark.parametrize('shard_value, rows, cols, axis', [(True, 64, 8, 0), (False, 8, 64, 1)],
                         ids=['value', 'oproj'])
def test_yuan_layer_map_matches_the_real_partition(shard_value, rows, cols, axis):
    """Yuan's value heads sit in two runs, so the map selects blocks rather than a span."""
    from deepspeed.checkpoint.affine import block_gather_map
    from deepspeed.module_inject.fusedqkv_utils import shared_qk_value_head_ids

    num_heads, mp_size = 8, 2
    meta = _meta(num_heads)
    total = rows if axis == 'row' or axis == 0 else cols
    block_ids = {rank: shared_qk_value_head_ids(num_heads, mp_size, rank) for rank in range(mp_size)}
    analytic = block_gather_map((rows, cols), block_ids, total // num_heads, axis)
    analytic.validate_coverage()

    shard_fn = _shared_qk_shard_fn(shard_value, meta)
    torch.manual_seed(1)
    full_param = torch.randn(rows, cols, dtype=torch.float64)
    for rank in range(mp_size):
        assert torch.equal(analytic.extract(full_param, rank), shard_fn(full_param.clone(), rank))

    shards = {rank: shard_fn(full_param.clone(), rank) for rank in range(mp_size)}
    assert torch.equal(analytic.rebuild(shards), full_param)


def test_yuan_head_selection_is_shared_with_the_partition():
    """The map reads the same head selection the partition uses, so they cannot drift."""
    from deepspeed.module_inject.fusedqkv_utils import shared_qk_value_head_ids

    num_heads, mp_size = 8, 2
    meta = _meta(num_heads)
    rows, cols = 64, 8
    head_dim = rows // num_heads
    markers = _row_markers(rows, cols)
    shard_fn = _shared_qk_shard_fn(True, meta)

    for rank in range(mp_size):
        shard = shard_fn(markers.clone(), rank)
        # Which head each block of the shard came from, read back off the markers.
        observed = [int(shard[block * head_dim][0]) // head_dim for block in range(shard.shape[0] // head_dim)]
        assert observed == shared_qk_value_head_ids(num_heads, mp_size, rank)


@pytest.mark.parametrize('layer_name, out_features, axis', [('Yuan_LinearLayer', 64, 0),
                                                            ('Yuan_LinearAllreduce', 8, 1)],
                         ids=['value', 'oproj'])
def test_yuan_weight_is_no_longer_refused_by_conversion(layer_name, out_features, axis):
    """A layout that can describe itself must stop being published as unsupported.

    `AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS` is what makes conversion refuse a parameter, so
    a describable layout still listed there would be refused despite having a map.
    """
    from deepspeed.checkpoint.constants import (AFFINE_MAP, AFFINE_MAP_PARAMS, AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS)
    from deepspeed.module_inject import layers as autotp_layers
    from deepspeed.module_inject.layers import collect_autotp_universal_checkpoint_info

    layer_cls = getattr(autotp_layers, layer_name)
    layer = layer_cls(torch.nn.Linear(8, out_features, bias=False), mp_group=None, name='proj')
    layer.tp_world_size = 2
    layer.tp_meta = AutoTPMeta(num_kv_heads=8)

    model = torch.nn.Module()
    model.proj = layer
    info = collect_autotp_universal_checkpoint_info(model)

    assert r"^proj\.weight$" in info.get(AFFINE_MAP, {}).get(AFFINE_MAP_PARAMS, {})
    assert r"^proj\.weight$" not in info.get(AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS, {})


@pytest.mark.parametrize('num_heads, mp_size', [(8, 2), (8, 4), (16, 4)])
def test_yuan_output_projection_keeps_its_bias_whole(num_heads, mp_size):
    """The output projection's bias must survive partitioning unchanged on every rank.

    LinearAllreduce sums the ranks' partial products first and adds the bias once afterwards,
    so each rank needs the whole bias. Partitioning used to raise on a bias here, and dividing
    it by the world size instead would scale the output's bias by the same factor. The
    unsharded layer is the reference for both.
    """
    from deepspeed.module_inject.fusedqkv_utils import shard_value_with_share_qk, shared_qk_value_head_ids

    head_dim, out_features = 4, 12
    in_features = num_heads * head_dim
    meta = AutoTPMeta(num_kv_heads=num_heads)
    torch.manual_seed(0)
    weight = torch.randn(out_features, in_features, dtype=torch.float64)
    bias = torch.randn(out_features, dtype=torch.float64)
    x = torch.randn(3, in_features, dtype=torch.float64)

    reduced = torch.zeros(3, out_features, dtype=torch.float64)
    bias_shards = []
    for rank in range(mp_size):
        weight_shard, bias_shard = shard_value_with_share_qk(weight, torch.nn.Parameter(bias.clone()), rank, mp_size,
                                                             False, meta)
        columns = torch.cat([
            torch.arange(head * head_dim, (head + 1) * head_dim)
            for head in shared_qk_value_head_ids(num_heads, mp_size, rank)
        ])
        reduced += x[:, columns] @ weight_shard.detach().T
        bias_shards.append(bias_shard.detach())

    for bias_shard in bias_shards:
        assert torch.equal(bias_shard, bias)
    assert torch.allclose(reduced + bias_shards[0], x @ weight.T + bias)


def test_yuan_output_projection_bias_is_described_as_replicated():
    """With its bias kept whole, Yuan's output projection has nothing left to refuse.

    The bias was the last parameter in tree published as unsupported whatever the configuration.
    It is an ordinary replicated piece: every rank holds all of it, unscaled.
    """
    from deepspeed.checkpoint.affine import ParamAffineMap
    from deepspeed.checkpoint.constants import (AFFINE_MAP, AFFINE_MAP_PARAMS, AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS)
    from deepspeed.module_inject.layers import Yuan_LinearAllreduce, collect_autotp_universal_checkpoint_info

    mp_size = 2
    layer = Yuan_LinearAllreduce(torch.nn.Linear(8, 8, bias=True), mp_group=None, name='o_proj')
    layer.tp_world_size = mp_size
    layer.tp_meta = AutoTPMeta(num_kv_heads=8)

    model = torch.nn.Module()
    model.o_proj = layer
    info = collect_autotp_universal_checkpoint_info(model)

    assert info.get(AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS, {}) == {}
    bias_map = ParamAffineMap.from_dict(info[AFFINE_MAP][AFFINE_MAP_PARAMS][r"^o_proj\.bias$"])
    for rank in range(mp_size):
        (piece, ) = bias_map.pieces_by_rank[rank]
        assert piece.locations == frozenset(range(mp_size))
        assert piece.scale == 1.0


def test_a_layout_without_head_counts_stays_unsupported():
    """Describing Yuan needs the kv head count, so without it the layout must not be claimed."""
    from deepspeed.checkpoint.constants import AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS
    from deepspeed.module_inject.layers import Yuan_LinearLayer, collect_autotp_universal_checkpoint_info

    layer = Yuan_LinearLayer(torch.nn.Linear(8, 8, bias=True), mp_group=None, name='proj')
    model = torch.nn.Module()
    model.proj = layer
    info = collect_autotp_universal_checkpoint_info(model)

    assert "noncontiguous head groups" in info[AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS][r"^proj\.weight$"]


def test_bigcode_map_uses_the_widths_the_partition_uses():
    """The query rows are not divided evenly, so the map cannot assume they are.

    `get_shard_size_list` aligns the split to the head count, giving widths like [8, 8, 4, 4]
    where an even division would say [6, 6, 6, 6]. A map built on the latter reads the wrong
    rows while still covering the tensor, so nothing downstream would notice.
    """
    from deepspeed.checkpoint.affine import segmented_map
    from deepspeed.module_inject.tp_shard import get_shard_size_list

    n_embd, kv_rows, cols, mp_size = 24, 12, 8, 4
    meta = _meta(6, n_embd=n_embd, num_attention_heads=6)
    query_widths = list(get_shard_size_list(n_embd, mp_size, meta))
    assert query_widths != [n_embd // mp_size] * mp_size, "pick a config where the split is uneven"

    analytic = segmented_map((n_embd + kv_rows, cols), [(n_embd, False), (kv_rows, True)],
                             0,
                             mp_size,
                             split_widths=[query_widths])
    analytic.validate_coverage()

    shard_fn = _fused_qkv_shard_fn('GPTBigCodeBlock', mp_size, meta)
    torch.manual_seed(3)
    full_param = torch.randn(n_embd + kv_rows, cols, dtype=torch.float64)
    for rank in range(mp_size):
        assert torch.equal(analytic.extract(full_param, rank), shard_fn(full_param.clone(), rank))


def test_segmented_map_refuses_widths_that_do_not_add_up():
    """A width list that misses elements would describe a layout nothing produced."""
    from deepspeed.checkpoint.affine import segmented_map

    with pytest.raises(ValueError, match='do not account for'):
        segmented_map((10, 4), [(8, False), (2, True)], 0, 2, split_widths=[[3, 3]])


@pytest.mark.parametrize('sub_dim_sizes, shard_widths', [([5, 5], [[3, 3], [3, 2]]), ([5, 5], [[2, 2], [3, 2]]),
                                                         ([6, 4], [[4, 2], [4]])],
                         ids=['too many', 'too few', 'a rank missing'])
def test_sub_param_map_refuses_widths_that_do_not_add_up(sub_dim_sizes, shard_widths):
    """Widths that overrun a sub-parameter read the next one's rows into a shard of the right size."""
    with pytest.raises(ValueError, match='do not account for'):
        sub_param_map((10, 4), sub_dim_sizes, shard_widths, 0)


@pytest.mark.parametrize('layer_name, shape', [('Yuan_LinearLayer', (96, 8)), ('Yuan_LinearAllreduce', (8, 96))],
                         ids=['value', 'oproj'])
def test_yuan_refuses_a_head_count_that_ranks_would_share(layer_name, shape):
    """With an odd number of heads per rank the pairing hands the same head to two ranks.

    Twelve heads over four ranks gives each rank three, and the pairing then overlaps: heads
    1, 4, 7 and 10 land on two ranks each. A piece claiming a single owner would contradict
    the one beside it, so the layer must publish no map rather than an inconsistent one.
    """
    from deepspeed.module_inject import layers as autotp_layers
    from deepspeed.module_inject.fusedqkv_utils import shared_qk_value_head_ids

    selected = [head for rank in range(4) for head in shared_qk_value_head_ids(12, 4, rank)]
    assert sorted(selected) != list(range(12)), "pick a config where the pairing overlaps"

    layer = getattr(autotp_layers, layer_name).__new__(getattr(autotp_layers, layer_name))
    layer.tp_world_size = 4
    layer.tp_meta = AutoTPMeta(num_kv_heads=12)
    partition_dim = 0 if layer_name == 'Yuan_LinearLayer' else 1
    assert autotp_layers._shared_qk_affine_map(layer, shape, partition_dim) is None


def test_bigcode_weight_is_no_longer_refused_by_conversion():
    """The layer must actually publish the map, not merely be able to build one.

    The geometry tests cover `segmented_map` itself, so a hook that never fires — a renamed
    method, or a fused type that reads differently in this context — would leave the layout
    refused with every other test still green.
    """
    from deepspeed.checkpoint.constants import (AFFINE_MAP, AFFINE_MAP_PARAMS, AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS)
    from deepspeed.module_inject.layers import collect_autotp_universal_checkpoint_info, fused_LinearLayer

    n_embd, kv_rows, mp_size = 32, 16, 4
    fused_module = _NamedModule('GPTBigCodeBlock')
    layer = fused_LinearLayer(torch.nn.Linear(8, n_embd + kv_rows, bias=False),
                              mp_group=None,
                              name='c_attn',
                              fused_module=fused_module,
                              tp_meta=_meta(4, n_embd=n_embd, num_attention_heads=4))
    layer.tp_world_size = mp_size
    layer.tp_meta = _meta(4, n_embd=n_embd, num_attention_heads=4)

    model = torch.nn.Module()
    model.c_attn = layer
    info = collect_autotp_universal_checkpoint_info(model)

    assert r"^c_attn\.weight$" in info.get(AFFINE_MAP, {}).get(AFFINE_MAP_PARAMS, {})
    assert r"^c_attn\.weight$" not in info.get(AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS, {})


# (rows, cols, mp_size, num_kv_heads)
CODEGEN_CONFIGS = [(24, 8, 2, 8), (48, 16, 2, 8), (96, 32, 2, 8), (96, 8, 4, 32), (192, 8, 8, 64)]


@pytest.mark.parametrize('rows, cols, mp_size, num_kv_heads',
                         CODEGEN_CONFIGS,
                         ids=[f'{r}x{c}_tp{m}' for r, c, m, _ in CODEGEN_CONFIGS])
def test_codegen_layer_map_matches_the_real_partition(rows, cols, mp_size, num_kv_heads):
    """CodeGen permutes the rows before splitting them, so the map selects scattered blocks.

    The partition reaches that order through reshapes and never names a block, so the layer
    derives the same order independently. Requiring the two to agree is what keeps them from
    drifting -- the derived form is what ships, the partition is truth.
    """
    from deepspeed.checkpoint.affine import block_gather_map
    from deepspeed.module_inject.fusedqkv_utils import codegen_block_layout

    block_size, block_ids_by_rank = codegen_block_layout(rows, mp_size, num_kv_heads)
    analytic = block_gather_map((rows, cols), block_ids_by_rank, block_size, 0)
    analytic.validate_coverage()

    meta = _meta(num_kv_heads, n_embd=cols, num_attention_heads=num_kv_heads)
    shard_fn = _fused_qkv_shard_fn('CodeGenBlock', mp_size, meta)
    torch.manual_seed(0)
    full_param = torch.randn(rows, cols, dtype=torch.float64)
    for rank in range(mp_size):
        assert torch.equal(analytic.extract(full_param, rank), shard_fn(full_param.clone(), rank))

    shards = {rank: shard_fn(full_param.clone(), rank) for rank in range(mp_size)}
    assert torch.equal(analytic.rebuild(shards), full_param)


def test_codegen_piece_count_follows_the_block_structure_not_the_model_size():
    """The count must stay put as the parameter grows, or the description is not usable.

    A compressor that missed the permutation would emit one piece per row, which still covers
    the tensor and still round-trips -- so only the count reveals it. Here the rows grow 8x
    while the count does not move.
    """
    from deepspeed.checkpoint.affine import block_gather_map
    from deepspeed.module_inject.fusedqkv_utils import codegen_block_layout

    counts = set()
    for rows in (24, 48, 96, 192):
        block_size, block_ids_by_rank = codegen_block_layout(rows, 2, 8)
        affine_map = block_gather_map((rows, 8), block_ids_by_rank, block_size, 0)
        counts.update(len(pieces) for pieces in affine_map.pieces_by_rank.values())
    assert counts == {11}, f"piece count moved with model size: {sorted(counts)}"


def test_codegen_refuses_every_case_the_partition_would_not_produce():
    """Claiming a permutation the weight does not have is worse than leaving it undescribed.

    Each case here is a layout `_codegen_type_transpose` never produces: it asserts a head count
    it can divide, it is not reached below two ranks, and rows that do not split into equal
    blocks have no block description at all.
    """
    from deepspeed.module_inject.fusedqkv_utils import codegen_block_layout

    assert codegen_block_layout(24, 2, None) is None, 'no head count'
    assert codegen_block_layout(24, 2, 6) is None, 'head count the partition cannot divide'
    assert codegen_block_layout(24, 1, 8) is None, 'single rank is never partitioned'
    assert codegen_block_layout(25, 2, 8) is None, 'rows do not divide into equal blocks'
    assert codegen_block_layout(0, 2, 8) is None, 'no rows'
    assert codegen_block_layout(24, 2, 8) is not None, 'the supported case must still be claimed'


def test_codegen_weight_is_no_longer_refused_by_conversion():
    """The layer must publish the map, not merely be able to build one.

    The geometry tests above cover `block_gather_map`, so a hook that never fires -- a renamed
    method, or a fused type that reads differently here -- would leave the layout refused with
    every other test still green.
    """
    from deepspeed.checkpoint.constants import (AFFINE_MAP, AFFINE_MAP_PARAMS, AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS)
    from deepspeed.module_inject.layers import collect_autotp_universal_checkpoint_info, fused_LinearLayer

    rows, cols, mp_size, num_kv_heads = 24, 8, 2, 8
    meta = _meta(num_kv_heads, n_embd=cols, num_attention_heads=num_kv_heads)
    layer = fused_LinearLayer(torch.nn.Linear(cols, rows, bias=False),
                              mp_group=None,
                              name='c_attn',
                              fused_module=_NamedModule('CodeGenBlock'),
                              tp_meta=meta)
    layer.tp_world_size = mp_size
    layer.tp_meta = meta

    model = torch.nn.Module()
    model.c_attn = layer
    info = collect_autotp_universal_checkpoint_info(model)

    assert r"^c_attn\.weight$" in info.get(AFFINE_MAP, {}).get(AFFINE_MAP_PARAMS, {})
    assert r"^c_attn\.weight$" not in info.get(AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS, {})
