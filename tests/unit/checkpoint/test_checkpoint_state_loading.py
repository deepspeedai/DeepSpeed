# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import torch

from deepspeed.checkpoint.autoep_universal import _load_keys


@pytest.mark.parametrize("zipfile_serialization", [True, False], ids=["zip", "legacy"])
def test_keys_of_an_expert_file_are_read_in_either_serialization_format(tmp_path, zipfile_serialization):
    """Files saved with ``checkpoint.checkpoint_serialization=false`` are not zip files, which cannot be memory-mapped."""
    path = str(tmp_path / "expert.pt")
    torch.save({"layer.experts.w1.0": torch.arange(4.0)}, path, _use_new_zipfile_serialization=zipfile_serialization)

    assert set(_load_keys(path)) == {"layer.experts.w1.0"}
