# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import torch

from deepspeed.checkpoint.autoep_universal import _load_keys
from deepspeed.checkpoint.utils import copy_state_except


class TestCopyStateExcept:
    """What a universal load keeps of a memory-mapped model-states file outside the module weights."""

    def test_values_that_share_objects_still_share_them_in_the_copy(self):
        shared = torch.arange(8.0)
        state = {"module": {"w": torch.ones(2)}, "a": shared, "b": shared, "c": shared[:4], "d": {"t": shared}}

        copied = copy_state_except(state, "module")

        assert copied["a"] is copied["b"] and copied["d"]["t"] is copied["a"]
        assert copied["c"].untyped_storage().data_ptr() == copied["a"].untyped_storage().data_ptr()
        assert copied["a"].untyped_storage().data_ptr() != shared.untyped_storage().data_ptr()
        assert torch.equal(copied["a"], shared)

    def test_the_module_weights_are_not_copied(self):
        module = {"w": torch.ones(2)}
        state = {"module": module, "iteration": 5}

        copied = copy_state_except(state, "module")

        assert copied["module"] is module
        assert copied["iteration"] == 5

    def test_a_state_without_the_kept_key_is_copied(self):
        copied = copy_state_except({"x": torch.zeros(1)}, "module")

        assert set(copied) == {"x"}


@pytest.mark.parametrize("zipfile_serialization", [True, False], ids=["zip", "legacy"])
def test_keys_of_an_expert_file_are_read_in_either_serialization_format(tmp_path, zipfile_serialization):
    """Files saved with ``checkpoint.checkpoint_serialization=false`` are not zip files, which cannot be memory-mapped."""
    path = str(tmp_path / "expert.pt")
    torch.save({"layer.experts.w1.0": torch.arange(4.0)}, path, _use_new_zipfile_serialization=zipfile_serialization)

    assert set(_load_keys(path)) == {"layer.experts.w1.0"}
