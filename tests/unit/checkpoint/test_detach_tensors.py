# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch

from deepspeed.checkpoint.utils import detach_tensors


class TestDetachTensors:
    """What ``_save_zero_checkpoint`` saves of a ZeRO optimizer shard."""

    def test_tensors_lose_requires_grad_and_keep_their_storage(self):
        master = torch.ones(16, requires_grad=True)
        source = {"fp32": [master[:4]], "state": {0: {"exp_avg": torch.zeros(4)}}, "step": 5}

        detached = detach_tensors(source)

        assert not detached["fp32"][0].requires_grad
        assert detached["fp32"][0].data_ptr() == master.data_ptr()
        assert detached["state"][0]["exp_avg"].data_ptr() == source["state"][0]["exp_avg"].data_ptr()
        assert detached["step"] == 5
        assert master.requires_grad  # the live tensor is untouched

    def test_tensors_stay_on_their_device(self):
        """Accelerator state is saved from the device, not first copied into host memory; a meta tensor stands in for
        it, since it cannot be copied anywhere."""
        partition = torch.empty(4, device="meta", requires_grad=True)

        assert detach_tensors([partition])[0].device == partition.device

    def test_ds_id_is_kept(self):
        partition = torch.ones(4, requires_grad=True)
        partition.ds_id = "7"

        assert detach_tensors((partition, ))[0].ds_id == "7"
