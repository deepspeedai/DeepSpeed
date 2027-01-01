# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

from abc import ABC, abstractmethod
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass

import torch
from torch.optim import Optimizer


@dataclass(frozen=True)
class ParameterSlice:
    """An owned span of an original parameter, excluding flat-buffer padding."""
    start: int
    numel: int
    offset: int
    identity: int
    shape: tuple
    fp32_state: bool
    rank: int = 0
    world_size: int = 1


class AdamWLowPrecision(Optimizer, ABC):
    """Shared layout/checkpoint contract for native low-precision AdamW recipes.

    Construct a concrete recipe, or select one with optimizer.params.flavor in
    the DeepSpeed configuration. Precision wrappers, not this class, own masters.
    """

    schema = 1

    def __init__(self, params, defaults, *, seed, backend):
        self._logical = {}
        self._layouts = {}
        self._gradients = {}
        self._gradient_scales = {}
        self.seed = seed
        self.backend = backend
        self.master_weights = None
        super().__init__(params, defaults)

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        for param in group["params"]:
            identity = len(self._logical)
            layout = ParameterSlice(0, param.numel(), 0, identity, tuple(param.shape), group.get("fp32_state", False))
            self._logical[param] = layout
            self._layouts[param] = [layout]

    def bind_partition(self, partition, parameters, offsets, partition_start, *, rank, world_size):
        """Called once by the owning wrapper after flattening/reordering."""
        layout = []
        partition_end = partition_start + partition.numel()
        for param, offset in zip(parameters, offsets):
            logical = self._logical[param]
            begin = max(partition_start, offset)
            end = min(partition_end, offset + logical.numel)
            if end > begin:
                layout.append(
                    ParameterSlice(begin - partition_start, end - begin, begin - offset, logical.identity,
                                   logical.shape, logical.fp32_state, rank, world_size))
        self._layouts[partition] = layout

    def set_gradient(self, param, gradient, *, scale=1.0):
        """Hand off an FP32 gradient and its combined loss-scale/clipping multiplier."""
        if scale != 1.0:
            gradient.mul_(scale)
        self._gradients[param] = gradient
        self._gradient_scales.pop(param, None)

    def zero_grad(self, set_to_none=True):
        self._gradients.clear()
        self._gradient_scales.clear()
        super().zero_grad(set_to_none=set_to_none)

    @abstractmethod
    def step(self, closure=None):
        pass

    def _checkpoint_identity(self):
        return {
            "flavor":
            self.flavor,
            "schema":
            self.schema,
            "backend":
            self.backend,
            "master_weights":
            self.master_weights,
            "seed":
            self.seed,
            "layouts":
            [[[asdict(span) for span in self._layouts[p]] for p in group["params"]] for group in self.param_groups],
            "dtypes": [[str(p.dtype) for p in group["params"]] for group in self.param_groups],
        }

    def state_dict(self):

        def include_identity(optimizer, state):
            state["low_precision"] = optimizer._checkpoint_identity()

        handle = self.register_state_dict_post_hook(include_identity, prepend=True)
        try:
            return super().state_dict()
        finally:
            handle.remove()

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict casts floating state to the parameter dtype.
        # Compressed bytes, FP32 scales, and fallback moments must keep their dtype.
        def move(value, device):
            if torch.is_tensor(value):
                return value.detach().to(device=device, copy=True)
            if isinstance(value, dict):
                return {k: move(v, device) for k, v in value.items()}
            if isinstance(value, list):
                return [move(v, device) for v in value]
            if isinstance(value, tuple):
                return tuple(move(v, device) for v in value)
            return deepcopy(value)

        restored = {}

        def preserve_state(optimizer, checkpoint):
            saved = checkpoint.get("low_precision")
            expected = optimizer._checkpoint_identity()
            if saved is None:
                raise ValueError("AdamWLowPrecision requires a recipe checkpoint, not an ordinary AdamW checkpoint")
            for key in ("flavor", "schema", "backend", "master_weights", "layouts", "dtypes"):
                if saved.get(key) != expected[key]:
                    raise ValueError(f"AdamWLowPrecision checkpoint {key} does not match the current optimizer")
            restored["checkpoint"] = checkpoint
            return {**checkpoint, "state": {}}

        def restore_state(optimizer):
            checkpoint = restored["checkpoint"]
            parameters = [p for group in optimizer.param_groups for p in group["params"]]
            saved_ids = [p for group in checkpoint["param_groups"] for p in group["params"]]
            id_map = dict(zip(saved_ids, parameters))
            state = defaultdict(dict)
            for index, value in checkpoint["state"].items():
                if index in id_map:
                    param = id_map[index]
                    state[param] = move(value, param.device)
                else:
                    state[index] = deepcopy(value)
            optimizer.state = state
            optimizer.seed = checkpoint["low_precision"]["seed"]
            optimizer._gradients.clear()
            optimizer._gradient_scales.clear()

        # Let caller pre-hooks transform the full checkpoint, then restore our
        # typed state before caller post-hooks inspect the loaded optimizer.
        before = self.register_load_state_dict_pre_hook(preserve_state)
        after = self.register_load_state_dict_post_hook(restore_state, prepend=True)
        try:
            super().load_state_dict(state_dict)
        finally:
            before.remove()
            after.remove()
