# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch

from deepspeed.checkpoint.utils import clone_tensors_for_torch_save


class TestCloneTensorsForTorchSave:

    def test_requires_grad_is_dropped_and_storage_is_new_by_default(self):
        source = {"fp32": [torch.ones(4, requires_grad=True)]}

        clone = clone_tensors_for_torch_save(source)

        assert not clone["fp32"][0].requires_grad
        assert clone["fp32"][0].data_ptr() != source["fp32"][0].data_ptr()

    def test_compact_host_tensors_can_skip_the_copy(self):
        compact = torch.ones(4, requires_grad=True)

        clone = clone_tensors_for_torch_save(compact, clone_compact_tensors=False)

        assert not clone.requires_grad
        assert clone.data_ptr() == compact.data_ptr()
        assert compact.requires_grad  # the live tensor is untouched

    def test_a_slice_of_a_larger_buffer_is_still_copied(self):
        flat = torch.ones(16, requires_grad=True)
        view = flat[:4]

        clone = clone_tensors_for_torch_save(view, clone_compact_tensors=False)

        assert clone.data_ptr() != view.data_ptr()
        assert clone.untyped_storage().nbytes() == 4 * clone.element_size()
