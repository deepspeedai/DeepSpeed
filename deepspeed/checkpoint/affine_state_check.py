# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Checks that the training state of a live engine is still right.

Silent corruption raises no error: a weight, a master copy or an optimizer state holds values that nothing computed. It
comes from hardware, and from bugs that store right values in the wrong place. :class:`AffineStateCheck` digests the
state of an engine where it lies (see :mod:`~deepspeed.checkpoint.affine_state_digest`) and asks:

- :meth:`~AffineStateCheck.verify`: do the ranks that hold the same elements hold the same bits, and are the weights
  the rounded fp32 master copy, as every optimizer step leaves them? Neither needs an earlier digest.
- :meth:`~AffineStateCheck.changes`: is the state still what :meth:`~AffineStateCheck.seal` saw? Nothing may write it
  between two optimizer steps, and a checkpoint, an offload or a move to another layout must bring all of it back.

A ZeRO partition has a single holder, so there is no second copy to compare it with, and a digest of the shard alone
would not survive a change of layout. These digests belong to the whole parameter, so an engine with other ranks,
another ZeRO stage or another tensor-parallel degree can be compared too.
"""

import math
from collections import Counter
from typing import Dict, Iterable, List, NamedTuple, Optional, Set, Tuple

import torch

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.zero.offload_states import _make_offload_state_key

from .affine import ParamAffineMap
from .affine_geometry import coordinate, row_major_strides
from .affine_state_digest import Digest, Disagreement, StateDigester, locate_change
from .zero_affine import (autotp_storage_affine_maps, zero_optimizer_storage_affine_maps, zero_optimizer_storage_shard,
                          zero_param_storage_affine_map)

__all__ = ['AffineStateCheck', 'StateProblem']

WEIGHT = 'weight'
MASTER = 'fp32'
# The master copy rounded to the weight's dtype. Not a state of its own, but what the weight must equal.
ROUNDED_MASTER = 'rounded fp32'


class StateProblem(NamedTuple):
    """One state of one parameter that is not what it should be.

    ``ranks`` are those that hold the damage: the copies that differ, or the holders of the changed element. ``index``
    is that element's place in the parameter, known when a single 16-bit word changed.
    """
    param: str
    state: str
    reason: str
    ranks: Tuple[int, ...] = ()
    index: Optional[Tuple[int, ...]] = None

    def __str__(self):
        place = '' if self.index is None else f' at {list(self.index)}'
        noun = 'ranks' if len(self.ranks) > 1 else 'rank'
        ranks = f' ({noun} {", ".join(map(str, self.ranks))})' if self.ranks else ''
        return f'{self.state} of {self.param}{place}{ranks}: {self.reason}'


def _refuse_unsupported(engine):
    from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer
    from deepspeed.moe.utils import has_moe_layers
    from deepspeed.runtime.reflow.engine import reflow_enabled
    if engine.pipeline_parallelism:
        raise NotImplementedError('The stages of a pipeline hold different parameters, so their ranks have no common '
                                  'list of digests to add up.')
    if engine.zenflow or engine.super_offload() or reflow_enabled(engine):
        raise NotImplementedError(
            'ZenFlow, SuperOffload and ReFlow step the fp32 master copy in the background, so there '
            'is no moment between two steps at which the state must be unchanged.')
    if has_moe_layers(engine.module)[0]:
        raise NotImplementedError(
            'The experts of a deepspeed.moe layer have the same names on ranks that hold different '
            'experts, so they have no common digest.')
    if any(isinstance(module, AutoEPMoELayer) for module in engine.module.modules()):
        raise NotImplementedError('The experts of an AutoEP layer are not covered yet.')


def _is_tensor_parallel(module):
    from deepspeed.utils import groups
    return any(groups.get_module_handle(part, '_ds_autotp_group') is not None for part in module.modules())


def _elementwise_keys(state):
    # offload_states() leaves its host copies beside the states, for the next offload; they go stale at the next step.
    host_copies = {_make_offload_state_key(key) for key in state}
    # A step counter is a state too, but not one with a value per element.
    return [
        key for key, value in state.items() if torch.is_tensor(value) and value.dim() > 0 and key not in host_copies
    ]


def _held_partition(param, affine_map, rank):
    # zero_param_storage_shard refuses a gathered parameter, because a write to its partition would not reach the
    # gathered copy. Reading is safe: the optimizer steps the partition, so it is always current.
    if hasattr(param, 'ds_id'):
        held = torch.Size(affine_map.shard_shapes[rank]).numel()
        return param.ds_tensor.data.view(-1).narrow(0, 0, held)
    return param.detach().view(-1)


class AffineStateCheck:
    """Checks the weights, fp32 master copy and optimizer states of ``engine``, in place.

    Collective over ``group``, the ranks that hold the engine's state, by default the world: they all create it, and
    call each method, at the same points. Creating it plans the digests from the engine's affine storage maps, so
    create it again after the engine changes its layout. The weights and the master copy are covered from the start,
    each optimizer state from the first optimizer step on.

    A check reads the whole state unless it is given ``params``, the names of the parameters to look at. Every rank
    passes the same ones. So a schedule can go around the parameters, a few at every step, instead of stopping for all
    of them once in a while.

    ZenFlow, SuperOffload and ReFlow step the master copy in the background, so their state is not at rest between two
    steps. The experts of a ``deepspeed.moe`` layer differ between ranks under one name, and the stages of a pipeline
    hold different parameters. All of these are refused, and so are AutoEP's experts for now.
    """

    def __init__(self, engine, group=None):
        _refuse_unsupported(engine)
        self._engine = engine
        self._group = group
        self._rank = dist.get_rank()
        self._params = dict(engine.module.named_parameters())
        if _is_tensor_parallel(engine.module):
            self._weight_maps = autotp_storage_affine_maps(engine.module, dp_group=engine.data_parallel_group)
            optimizer_maps = autotp_storage_affine_maps(engine.module, optimizer_states=True)
        else:
            self._weight_maps = {
                name: zero_param_storage_affine_map(param, getattr(param, '_dp_group', engine.seq_data_parallel_group))
                for name, param in self._params.items()
            }
            optimizer_maps = dict(zip(self._params, zero_optimizer_storage_affine_maps(self._params.values())))
        # None for a parameter that ZeRO keeps no master copy of: a frozen one, or any without ZeRO.
        self._zero_maps = {name: affine_map for name, affine_map in optimizer_maps.items() if affine_map}
        # ZeRO-1/2 keeps the states of a parameter group in one flat partition; ZeRO-3 knows a parameter's itself.
        groups = getattr(engine.optimizer, 'bit16_groups', ())
        self._zero_group = {param: index for index, group in enumerate(groups) for param in group}
        self._digesters: Dict[Tuple[Tuple[str, str], ...], StateDigester] = {}
        self._digest_weights: Dict = {}  # shared by the digesters
        # The digests that changes() compares with, and the parameters they were made of.
        self._sealed: Optional[Tuple[Dict[Tuple[str, str], Digest], Set[str]]] = None

    def digests(self, params: Optional[Iterable[str]] = None) -> Dict[Tuple[str, str], Digest]:
        """``{(parameter, state): digest}``, equal for equal state in any layout.

        A state whose copies differ has no digest and is left out; :meth:`verify` names it.
        """
        digests, _ = self._digest(self._stored_states(self._chosen(params)))
        return digests

    def verify(self, params: Optional[Iterable[str]] = None, seal: bool = False) -> List[StateProblem]:
        """What is wrong with the state as it is, without a digest from before.

        With ``seal``, also remember this state for :meth:`changes`, without another pass over it.
        """
        chosen = self._chosen(params)
        rounded_masters = [(name, ROUNDED_MASTER) for name in self._zero_maps if name in chosen]
        digests, disagreements = self._digest(self._stored_states(chosen) + rounded_masters)
        rounded = {name: digests.pop((name, state)) for name, state in rounded_masters if (name, state) in digests}
        # Master copies that differ are reported as such, not once more for what they round to.
        problems = [self._odd_copies(key, copies) for key, copies in disagreements if key[1] != ROUNDED_MASTER]
        for param, digest in rounded.items():
            # Weights whose copies differ have no digest, and are reported already.
            weight = digests.get((param, WEIGHT), digest)
            if weight != digest:
                index, ranks = self._locate(param, WEIGHT, digest, weight)
                problems.append(StateProblem(param, WEIGHT, 'it is not the rounded fp32 master copy', ranks, index))
        if seal:
            self._sealed = digests, chosen
        return problems

    def seal(self, params: Optional[Iterable[str]] = None) -> None:
        """Remember the state as it is now, for :meth:`changes`, instead of what was sealed before."""
        chosen = self._chosen(params)
        self._sealed = self.digests(chosen), chosen

    def changes(self, since: Optional[Dict[Tuple[str, str], Digest]] = None) -> List[StateProblem]:
        """Which states differ from the sealed ones, or from ``since``, the :meth:`digests` of any engine.

        Only the parameters that were sealed, or that ``since`` has, are looked at.
        """
        if since is not None:
            before, chosen = since, self._chosen({param for param, _ in since})
        elif self._sealed is not None:
            before, chosen = self._sealed
        else:
            raise RuntimeError('There is nothing to compare with yet; call seal() first.')
        digests, disagreements = self._digest(self._stored_states(chosen))
        problems = [self._odd_copies(key, copies, before.get(key)) for key, copies in disagreements]
        for (param, state), digest in digests.items():
            if (param, state) in before and before[param, state] != digest:
                index, ranks = self._locate(param, state, before[param, state], digest)
                problems.append(StateProblem(param, state, 'it changed', ranks, index))
        return problems

    def _chosen(self, params) -> Set[str]:
        if params is None:
            return set(self._params)
        chosen = set(params)
        unknown = sorted(chosen - set(self._params))
        if unknown:
            raise ValueError(f'The engine has no parameters named {unknown}.')
        return chosen

    def _stored_states(self, chosen: Set[str]) -> List[Tuple[str, str]]:
        """Every ``(parameter, state)`` of these parameters that the engine stores with one value per element."""
        stored = [(name, WEIGHT) for name in self._params if name in chosen]
        for name in self._params:
            if name in chosen:
                if name in self._zero_maps:
                    stored.append((name, MASTER))
                stored.extend((name, state) for state in _elementwise_keys(self._optimizer_states(name)))
        return stored

    def _optimizer_states(self, name):
        """The optimizer's states of a parameter by key.

        Under ZeRO they are those of the flat partition it lies in, which every rank has, also one that holds no part
        of this parameter. So every rank finds the same keys.
        """
        param, optimizer = self._params[name], self._engine.optimizer
        if optimizer is None:
            return {}
        if name not in self._zero_maps:
            # DeepSpeed's optimizers wrap the one that keeps the states; without ZeRO in fp32 there is no wrapper.
            return getattr(optimizer, 'optimizer', optimizer).state.get(param, {})
        if hasattr(param, 'ds_id'):
            group = optimizer.grad_position[optimizer.get_param_id(param)][0]
            # With a part of the optimizer offloaded, another one steps the groups that stay on the device.
            owner = optimizer._sub_group_optimizer(group)
            return owner.state.get(optimizer.fp32_partitioned_groups_flat[group], {})
        return optimizer.optimizer.state.get(optimizer.single_partition_of_fp32_groups[self._zero_group[param]], {})

    def _map(self, name, state) -> ParamAffineMap:
        if state == WEIGHT or name not in self._zero_maps:
            return self._weight_maps[name]
        return self._zero_maps[name]

    def _shard(self, name, state):
        param = self._params[name]
        if state == WEIGHT:
            return _held_partition(param, self._weight_maps[name], self._rank)
        if name not in self._zero_maps:
            return self._optimizer_states(name)[state].view(-1)
        if state in (MASTER, ROUNDED_MASTER):
            master = zero_optimizer_storage_shard(param)
            return master.to(param.dtype) if state == ROUNDED_MASTER and param.dtype.itemsize != 2 else master
        if hasattr(param, 'ds_id') or param._hp_mapping is None:
            return zero_optimizer_storage_shard(param, state)
        # ZeRO-1/2 links only the states of its first parameter group to the parameters (#8911), so take this rank's
        # range from where the optimizer keeps them.
        address = param._hp_mapping.get_hp_fragment_address()
        return self._optimizer_states(name)[state].narrow(0, address.start, address.numel)

    def _digest(self, states: List[Tuple[str, str]]) -> Tuple[Dict[Tuple[str, str], Digest], List[Disagreement]]:
        key = tuple(states)
        if key not in self._digesters:
            self._digesters[key] = StateDigester({
                (name, state): self._map(name, state)
                for name, state in states
            }, self._rank, self._digest_weights)
        digester = self._digesters[key]
        shards = {(name, state): self._shard(name, state) for name, state in states}
        # The digester rounds to a two-byte dtype itself, a chunk at a time: a rounded copy of the model may not fit.
        dtypes = {(name, state): self._params[name].dtype for name, state in states if state == ROUNDED_MASTER}
        part = digester.local(shards, {key: dtype for key, dtype in dtypes.items() if dtype.itemsize == 2})
        device = get_accelerator().current_device_name()
        sums, own_copies = part.sums.to(device), part.copies.to(device)
        copies = own_copies.clone()
        dist.all_reduce(sums, group=self._group)
        # ZeRO-3 has no copies to compare.
        if copies.numel():
            dist.all_reduce(copies, op=dist.ReduceOp.MAX, group=self._group)
        digests, differing = digester.combine(sums, copies)
        if not differing:
            return digests, []
        return digests, digester.disagreements(differing, sums, self._gathered(own_copies[differing]))

    def _gathered(self, rows):
        """``{global rank: its rows}``. Only for damage: what it moves grows with the number of ranks."""
        world_size = dist.get_world_size(group=self._group)
        # Gloo wants the output stacked along the input's first axis.
        gathered = torch.empty(world_size * rows.shape[0], rows.shape[1], dtype=rows.dtype, device=rows.device)
        dist.all_gather_into_tensor(gathered, rows, group=self._group)
        rows_by_rank = {}
        for group_rank, rank_rows in enumerate(gathered.view(world_size, *rows.shape).cpu()):
            # The maps name holders by global rank.
            rank = group_rank if self._group is None else dist.get_global_rank(self._group, group_rank)
            rows_by_rank[rank] = rank_rows
        return rows_by_rank

    def _odd_copies(self, key, copies, before=None) -> StateProblem:
        """The holders whose copy isn't ``before``, or without such a copy, isn't the most common one."""
        param, state = key
        (sound, votes), *others = Counter(copies.values()).most_common()
        if before in copies.values():
            sound = before
        elif votes == others[0][1]:
            # No copy is the most common, so any of them may be the damaged one.
            sound = None
        ranks = tuple(rank for rank, copy in copies.items() if copy != sound)
        index = None
        distinct = sorted(set(copies.values()))
        if len(distinct) == 2:
            index, _ = self._locate(param, state, *distinct)
        return StateProblem(param, state, 'its copies differ', ranks, index)

    def _locate(self, name, state, before, after):
        """The index of the one element that differs and the ranks that hold it, or ``(None, ())``."""
        param = self._params[name]
        affine_map = self._map(name, state)
        element_size = self._shard(name, state).element_size()
        words_per_element = max(1, element_size // 2)
        located = locate_change(before, after, affine_map.numel * words_per_element)
        if located is None:
            return None, ()
        element = located[0] // words_per_element
        # A map of flat storage has no shape but its size, and a tensor-parallel parameter only has its part's.
        shape = getattr(param, 'ds_shape', param.shape)
        if math.prod(shape) != affine_map.numel:
            shape = affine_map.logical_shape
        return coordinate(element, row_major_strides(shape), shape), _holders_of(affine_map, element)


def _holders_of(affine_map, element):
    for pieces in affine_map.pieces_by_rank.values():
        for piece in pieces:
            offset = element - piece.source_offset
            if piece.numel and offset >= 0 and coordinate(offset, piece.source_strides, piece.shape) is not None:
                return tuple(sorted(piece.locations))
    return ()
