# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch

from deepspeed.checkpoint import aio_io


class TestLocatingTensorsInAShard:
    """ZeRO's optimizer shards hold the fp32 partitions as slices of parameters, saved with ``requires_grad=True``."""

    def test_a_partition_saved_with_requires_grad_is_located_in_the_file(self, tmp_path):
        partition = torch.nn.Parameter(torch.arange(4096, dtype=torch.float32))
        path = str(tmp_path / "shard.pt")
        torch.save({"fp32": partition[:4000]}, path)

        shard = torch.load(path, mmap=True, weights_only=False)
        tensor = shard["fp32"]
        assert tensor.requires_grad
        base = aio_io.mapping_base(path)
        offset = aio_io.tensor_file_offset(path, tensor, base, tmp_path.joinpath("shard.pt").stat().st_size)

        assert offset is not None
        with open(path, "rb") as f:
            f.seek(offset)
            assert f.read(16) == tensor[:4].detach().numpy().tobytes()
