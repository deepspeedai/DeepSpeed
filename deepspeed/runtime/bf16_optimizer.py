# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from collections import OrderedDict
import torch
import sys
from torch._utils import _unflatten_dense_tensors
from deepspeed.runtime.utils import flatten_dense_tensors as _flatten_dense_tensors, set_tensor_data
from deepspeed import comm as dist
from deepspeed.runtime.constants import PIPE_REPLICATED
from deepspeed.runtime.base_optimizer import ZeROOptimizer
from deepspeed.runtime.zero.flat_param_metadata import (ZeROFlatParamMetadata, ZeROFlatPartitionMetadata)
from packaging import version as pkg_version
from deepspeed.git_version_info import version
from deepspeed.runtime.utils import (get_global_norm_of_tensors, clip_tensors_by_global_norm, DummyOptim,
                                     align_dense_tensors, all_gather_dp_groups, is_model_parallel_parameter,
                                     see_memory_usage, get_norm_with_moe_layers, is_invalid_grad_norm,
                                     is_optimized_parameter, nonfinite_sentinel_for_slices, split_tp_replicated_tensor,
                                     validate_muon_tp_replicated_param)
from deepspeed.utils import link_hp_params, lazy_init_hp_params_optimizer_state, fragment_address, groups
from deepspeed.moe.utils import is_moe_param, is_moe_param_group
from deepspeed.utils.bwc import bwc_tensor_model_parallel_rank
from deepspeed.utils.torch import register_grad_hook
from deepspeed.checkpoint import enable_universal_checkpoint
from deepspeed.checkpoint.constants import UNIVERSAL_CHECKPOINT_INFO
from deepspeed.checkpoint.constants import (DS_VERSION, PARTITION_COUNT, BASE_OPTIMIZER_STATE,
                                            SINGLE_PARTITION_OF_FP32_GROUPS, CLIP_GRAD, GROUP_PADDINGS,
                                            PARAM_SLICE_MAPPINGS)
from deepspeed.module_inject.auto_ep_folding import (apply_folding_correction_to_grad_buffer,
                                                     clear_autoep_folding_gradient_corrected)

setattr(sys.modules[__name__], 'fragment_address', fragment_address)


def print_rank_0(message, debug=False, force=False):
    if dist.get_rank() == 0 and (debug or force):
        print(message)


class BF16_Optimizer(ZeROOptimizer):

    def __init__(self,
                 init_optimizer,
                 param_names,
                 bfloat16_config,
                 mpu=None,
                 clip_grad=0.0,
                 norm_type=2,
                 allgather_bucket_size=5000000000,
                 dp_process_group=None,
                 timers=None,
                 grad_acc_dtype=None,
                 has_moe_layers=False,
                 torch_autocast_enabled=False,
                 communication_data_type=None):
        super().__init__()
        self.torch_autocast_enabled = torch_autocast_enabled
        self.communication_data_type = communication_data_type
        see_memory_usage('begin bf16_optimizer', force=True)
        self.timers = timers
        self.optimizer = init_optimizer
        from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam
        self._uses_muon = isinstance(init_optimizer, MuonWithAuxAdam)
        if self._uses_muon:
            from deepspeed.utils.groups import _is_dense_data_parallel
            dense_dp = mpu is None or _is_dense_data_parallel(mpu)
            if grad_acc_dtype != torch.float32 or has_moe_layers or not dense_dp:
                raise ValueError("BF16 Muon currently requires FP32 accumulation, dense DP and eager execution")
            for group in init_optimizer.param_groups:
                if group.get('use_muon', False):
                    for param in group['params']:
                        if param.ndim != 2 or getattr(param, 'is_expert_group', False):
                            raise ValueError("BF16 Muon currently supports dense two-dimensional matrices only")
        self.param_names = param_names
        self.using_real_optimizer = not isinstance(self.optimizer, DummyOptim)

        assert bfloat16_config.enabled, "BF16Optimizer: requires bfloat16 to be enabled"
        assert grad_acc_dtype in [torch.float32, torch.bfloat16
                                  ], f"BF16Optimizer: Unsupported gradient accumulation data type: {grad_acc_dtype}"
        self.grad_acc_dtype = grad_acc_dtype

        # BF16 doesn't use loss scaling, but these attributes are needed for API compatibility
        self.custom_loss_scaler = False
        self.external_loss_scale = None
        self.torch_autocast_gradscaler = None
        self.overflow = False

        self.immediate_grad_update = bfloat16_config.immediate_grad_update

        self.clip_grad = clip_grad
        self.norm_type = norm_type
        self.mpu = mpu
        self.autoep_folding_tp_group = None
        self.autoep_folding_spec = None
        self.allgather_bucket_size = int(allgather_bucket_size)
        self.dp_process_group = dp_process_group
        self.dp_rank = dist.get_rank(group=self.dp_process_group)
        self.has_moe_layers = has_moe_layers
        self.non_expert_gradients = []
        self.real_dp_process_group = [dp_process_group for i in range(len(self.optimizer.param_groups))]
        if self.has_moe_layers:
            self._configure_moe_settings()

        # Use torch (un)flatten ops
        self.flatten = _flatten_dense_tensors
        self.unflatten = _unflatten_dense_tensors

        #align nccl all-gather send buffers to 4-bye boundary
        self.nccl_start_alignment_factor = 2  # 4-byte alignment/sizeof(fp16) = 2

        # Build BF16/FP32 groups
        self.bf16_groups = []
        self.bf16_groups_flat = []
        self.bf16_partitioned_groups = []

        self.fp32_groups_flat_partition = []

        # Maintain different fp32 gradients views for convenience
        self.fp32_groups_gradients = []
        self.fp32_groups_gradient_dict = {}
        self.fp32_groups_gradients_flat = []
        self.fp32_groups_actual_gradients_flat = []
        self.fp32_groups_gradient_flat_partition = []
        self.fp32_groups_has_gradients = []

        self.group_paddings = []
        self._muon_exchange_layouts = []
        if self.using_real_optimizer:
            self._setup_for_real_optimizer()

        see_memory_usage('end bf16_ optimizer', force=True)

    def destroy(self):
        if not self.using_real_optimizer:
            return
        for i, _ in enumerate(self.optimizer.param_groups):
            for p in self.bf16_groups[i]:
                if getattr(p, '_hp_mapping', None):
                    p._hp_mapping = None
                # _update_hp_grad() leaves a view of the fp32 gradient buffer here; a model kept after
                # destroy() would otherwise keep the whole buffer alive.
                if getattr(p, '_hp_grad', None) is not None:
                    p._hp_grad = None
        for hook in self._grad_acc_hooks:
            hook.remove()
        print_rank_0("Removed grad acc hooks")

    def _configure_moe_settings(self):
        assert any(
            [is_moe_param_group(group) for group in self.optimizer.param_groups]
        ), "The model has moe layers, but None of the param groups are marked as MoE. Create a param group with 'moe' key set to True before creating optimizer"

        for i, group in enumerate(self.optimizer.param_groups):
            if is_moe_param_group(group):
                assert all([is_moe_param(param)
                            for param in group['params']]), "All params in MoE group must be MoE params"
                self.real_dp_process_group[i] = groups._get_expert_data_parallel_group(group['name'])
        self.expert_gradients = {}
        if self.has_moe_layers:
            for key in groups._get_expert_data_parallel_group_dict().keys():
                self.expert_gradients[key] = []

    def _setup_for_real_optimizer(self):
        self.partition_count = [dist.get_world_size(group=pg) for pg in self.real_dp_process_group]

        for i, param_group in enumerate(self.optimizer.param_groups):
            real_dp_world_size = dist.get_world_size(group=self.real_dp_process_group[i])
            see_memory_usage(f'before initializing group {i}', force=True)

            partition_id = dist.get_rank(group=self.real_dp_process_group[i])

            # grab the original list
            trainable_parameters = [param for param in param_group['params'] if is_optimized_parameter(param)]
            self.bf16_groups.append(trainable_parameters)

            # create flat bf16 params
            self.bf16_groups_flat.append(
                self._flatten_dense_tensors_aligned(self.bf16_groups[i],
                                                    self.nccl_start_alignment_factor * real_dp_world_size))
            # Make bf16 params point to flat tensor storage
            self._update_storage_to_flattened_tensor(tensor_list=self.bf16_groups[i],
                                                     flat_tensor=self.bf16_groups_flat[i])

            # divide flat weights into equal sized partitions
            partition_size = self.bf16_groups_flat[i].numel() // real_dp_world_size
            bf16_dp_partitions = [
                self.bf16_groups_flat[i].narrow(0, dp_index * partition_size, partition_size)
                for dp_index in range(real_dp_world_size)
            ]
            self.bf16_partitioned_groups.append(bf16_dp_partitions)

            # create fp32 params partition
            self.fp32_groups_flat_partition.append(bf16_dp_partitions[partition_id].clone().float().detach())
            self.fp32_groups_flat_partition[i].requires_grad = True

            num_elem_list = [t.numel() for t in self.bf16_groups[i]]

            # Expose the original parameter layout on the flat optimizer tensor so
            # custom optimizers can recover shapes and boundaries, matching the
            # metadata that the standard ZeRO-1/2 optimizer attaches.
            partition_start = partition_id * partition_size
            partition_end = partition_start + partition_size
            flat_offset = 0
            flat_params = []
            for flat_index, param in enumerate(self.bf16_groups[i]):
                numel = num_elem_list[flat_index]
                overlap_start = max(flat_offset, partition_start)
                overlap_end = min(flat_offset + numel, partition_end)
                local_numel = max(0, overlap_end - overlap_start)
                local_offset = overlap_start - partition_start if local_numel else -1
                flat_params.append(
                    ZeROFlatParamMetadata(original_index=flat_index,
                                          flat_index=flat_index,
                                          shape=param.shape,
                                          numel=numel,
                                          flat_offset=flat_offset,
                                          padding=0,
                                          local_offset=local_offset,
                                          local_numel=local_numel,
                                          requires_grad=param.requires_grad))
                flat_offset += numel
            fp32_partition = self.fp32_groups_flat_partition[i]
            fp32_partition.ds_zero_flat_partition = True
            fp32_partition.ds_zero_flat_partition_metadata = ZeROFlatPartitionMetadata(
                group_index=i,
                global_numel=self.bf16_groups_flat[i].numel(),
                partition_start=partition_start,
                partition_numel=partition_size,
                dp_group=self.real_dp_process_group[i],
                dp_world_size=real_dp_world_size,
                params=tuple(flat_params))

            self._muon_exchange_layouts.append(
                self._build_muon_exchange_layout(num_elem_list, partition_size, real_dp_world_size, partition_id
                                                 ) if param_group.get('use_muon', False) else None)

            # create fp32 gradients
            fp32_flat_buffer = torch.zeros_like(self.bf16_groups_flat[i], dtype=self.grad_acc_dtype)
            self.fp32_groups_gradients_flat.append(fp32_flat_buffer)
            if self.has_moe_layers and is_moe_param_group(param_group):
                self.expert_gradients[param_group['name']].append(fp32_flat_buffer)
            else:
                self.non_expert_gradients.append(fp32_flat_buffer)

            # track individual fp32 gradients for entire model
            fp32_gradients = self._split_flat_tensor(flat_tensor=self.fp32_groups_gradients_flat[i],
                                                     num_elem_list=num_elem_list)
            self.fp32_groups_gradients.append(fp32_gradients)
            self.fp32_groups_gradient_dict[i] = fp32_gradients

            # flat tensor corresponding to actual fp32 gradients (i.e., minus alignment padding)
            length_without_padding = sum(num_elem_list)
            self.fp32_groups_actual_gradients_flat.append(
                torch.narrow(self.fp32_groups_gradients_flat[i], 0, 0, length_without_padding))

            # flat tensor corresponding to gradient partition
            self.fp32_groups_gradient_flat_partition.append(
                torch.narrow(self.fp32_groups_gradients_flat[i], 0, partition_id * partition_size, partition_size))

            # track fp32 gradient updates
            self.fp32_groups_has_gradients.append([False] * len(self.bf16_groups[i]))

            # Record padding required for alignment
            if partition_id == dist.get_world_size(group=self.real_dp_process_group[i]) - 1:
                padding = self.bf16_groups_flat[i].numel() - length_without_padding
            else:
                padding = 0

            self.group_paddings.append(padding)

            # update optimizer param groups to reference fp32 params partition
            param_group['params'] = [self.fp32_groups_flat_partition[i]]

            see_memory_usage(f'after initializing group {i}', force=True)

        self._grad_acc_hooks = []
        if self.immediate_grad_update:
            self.create_grad_acc_hooks()

        # Need optimizer states initialized before linking lp to optimizer state
        self._link_all_hp_params()
        self._hp_optimizer_states_linked = False
        self._enable_universal_checkpoint()
        self._param_slice_mappings = self._create_param_mapping()

    @staticmethod
    def _build_muon_exchange_layout(num_elem_list, partition_size, world_size, rank):
        """Precompute the slices needed to reconstruct locally-owned split matrices."""
        matrix_ranges = []
        offset = 0
        for count in num_elem_list:
            matrix_ranges.append((offset, offset + count))
            offset += count

        partition_start = rank * partition_size
        partition_end = partition_start + partition_size
        local_matrices = []
        has_split_matrix = any(matrix_start // partition_size != (matrix_end - 1) // partition_size
                               for matrix_start, matrix_end in matrix_ranges)
        for param_index, (matrix_start, matrix_end) in enumerate(matrix_ranges):
            left = max(matrix_start, partition_start)
            right = min(matrix_end, partition_end)
            if left < right:
                first_owner = matrix_start // partition_size
                last_owner = (matrix_end - 1) // partition_size
                is_split = first_owner != last_owner
                local_matrices.append(
                    (param_index, left - partition_start, left - matrix_start, right - left, is_split))

        input_split_sizes = [0] * world_size
        send_ranges = []
        for destination in range(world_size):
            destination_start = destination * partition_size
            destination_end = destination_start + partition_size
            for matrix_start, matrix_end in matrix_ranges:
                if destination == rank or max(matrix_start, destination_start) >= min(matrix_end, destination_end):
                    continue
                left = max(matrix_start, partition_start)
                right = min(matrix_end, partition_end)
                if left < right:
                    send_ranges.append((left - partition_start, right - left))
                    input_split_sizes[destination] += right - left

        output_split_sizes = [0] * world_size
        recv_ranges = []
        recv_offset = 0
        for source in range(world_size):
            source_start = source * partition_size
            source_end = source_start + partition_size
            for param_index, (matrix_start, matrix_end) in enumerate(matrix_ranges):
                if source == rank or max(matrix_start, partition_start) >= min(matrix_end, partition_end):
                    continue
                left = max(matrix_start, source_start)
                right = min(matrix_end, source_end)
                if left < right:
                    recv_ranges.append((recv_offset, param_index, left - matrix_start, right - left))
                    recv_offset += right - left
                    output_split_sizes[source] += right - left

        return {
            'has_split_matrix': has_split_matrix,
            'input_split_sizes': input_split_sizes,
            'output_split_sizes': output_split_sizes,
            'send_ranges': send_ranges,
            'recv_ranges': recv_ranges,
            'local_matrices': local_matrices,
        }

    def configure_autoep_folding_tp_gradient_reduction(self, folding_spec):
        if folding_spec is None or folding_spec.tp_size <= 1:
            self.autoep_folding_tp_group = None
            self.autoep_folding_spec = None
            return
        self.autoep_folding_tp_group = groups.get_tensor_model_parallel_group()
        self.autoep_folding_spec = folding_spec

    def _enable_universal_checkpoint(self):
        self._universal_checkpoint_info = None
        for lp_param_group in self.bf16_groups:
            if self._universal_checkpoint_info is None:
                for param in lp_param_group:
                    autotp_uc_info = getattr(param, UNIVERSAL_CHECKPOINT_INFO, None)
                    if autotp_uc_info is not None:
                        self._universal_checkpoint_info = autotp_uc_info
                        break
            enable_universal_checkpoint(param_list=lp_param_group)

    def _get_universal_checkpoint_info(self):
        return getattr(self, '_universal_checkpoint_info', None)

    def _create_param_mapping(self):
        param_mapping = []
        for i, _ in enumerate(self.optimizer.param_groups):
            param_mapping_per_group = OrderedDict()
            for lp in self.bf16_groups[i]:
                if lp._hp_mapping is not None:
                    lp_name = self.param_names[lp]
                    param_mapping_per_group[lp_name] = lp._hp_mapping.get_hp_fragment_address()
            param_mapping.append(param_mapping_per_group)

        return param_mapping

    def _link_all_hp_params(self):
        for i, _ in enumerate(self.optimizer.param_groups):
            real_dp_world_size = dist.get_world_size(group=self.real_dp_process_group[i])

            # Link bf16 and fp32 params in partition
            partition_id = dist.get_rank(group=self.real_dp_process_group[i])
            partition_size = self.bf16_groups_flat[i].numel() // real_dp_world_size
            flat_hp_partition = self.fp32_groups_flat_partition[i]
            link_hp_params(lp_param_list=self.bf16_groups[i],
                           flat_hp_partition=flat_hp_partition,
                           gradient_dict=self.fp32_groups_gradient_dict,
                           offload_gradient_dict=None,
                           use_offload=False,
                           param_group_index=i,
                           partition_start=partition_id * partition_size,
                           partition_size=partition_size,
                           dp_group=self.real_dp_process_group[i])
            # Unlike ZeRO's fragment lists, BF16's gradient dictionary includes every parameter.
            for param_index, lp_param in enumerate(self.bf16_groups[i]):
                lp_param._index_in_param_group = param_index

    def _lazy_init_hp_params_optimizer_state(self):
        if not self._hp_optimizer_states_linked:
            for i, _ in enumerate(self.optimizer.param_groups):
                lazy_init_hp_params_optimizer_state(self.bf16_groups[i], self.fp32_groups_flat_partition[i],
                                                    self.optimizer.state)
            self._hp_optimizer_states_linked = True

    def _relink_hp_params_optimizer_state(self):
        """Link the optimizer state into the params' fragments again: loading a checkpoint replaces the state's
        tensors, and _link_all_hp_params() rebuilds the fragments without it. Before the first step the state is
        empty, and step() links it."""
        self._hp_optimizer_states_linked = False
        if any(self.optimizer.state.values()):
            self._lazy_init_hp_params_optimizer_state()

    def _split_flat_tensor(self, flat_tensor, num_elem_list):
        assert sum(num_elem_list) <= flat_tensor.numel()
        tensor_list = []
        offset = 0
        for num_elem in num_elem_list:
            dense_tensor = torch.narrow(flat_tensor, 0, offset, num_elem)
            tensor_list.append(dense_tensor)
            offset += num_elem

        return tensor_list

    def _update_storage_to_flattened_tensor(self, tensor_list, flat_tensor):
        updated_params = self.unflatten(flat_tensor, tensor_list)
        for p, q in zip(tensor_list, updated_params):
            set_tensor_data(p, q)

    def _flatten_dense_tensors_aligned(self, tensor_list, alignment):
        return self.flatten(align_dense_tensors(tensor_list, alignment))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise NotImplementedError(f'{self.__class__} does not support closure.')

        self.overflow = False
        non_expert_grads_for_norm, expert_grads_for_norm = self.get_grads_for_norm()
        non_expert_groups_norm = get_global_norm_of_tensors(input_tensors=non_expert_grads_for_norm,
                                                            mpu=self.mpu,
                                                            norm_type=self.norm_type)
        all_groups_norm = non_expert_groups_norm
        if self.has_moe_layers:
            all_groups_norm = get_norm_with_moe_layers(non_expert_groups_norm,
                                                       mpu=self.mpu,
                                                       expert_tensors=expert_grads_for_norm,
                                                       norm_type=self.norm_type)

        self._global_grad_norm = all_groups_norm

        if is_invalid_grad_norm(all_groups_norm):
            self.overflow = True
            self._global_grad_norm = float("inf")
            self.clear_hp_grads()
            self.clear_lp_grads()
            return
        if self.clip_grad > 0.:
            clip_tensors_by_global_norm(input_tensors=self.get_grads_for_norm(for_clipping=True),
                                        max_norm=self.clip_grad,
                                        global_norm=all_groups_norm,
                                        mpu=self.mpu)

        for param_partition, grad_partition in zip(self.fp32_groups_flat_partition,
                                                   self.fp32_groups_gradient_flat_partition):
            # In case of grad acc dtype different than FP32, need to cast to high precision.
            param_partition.grad = grad_partition.to(
                param_partition.dtype) if grad_partition.dtype != param_partition.dtype else grad_partition

        if self._uses_muon:
            self._prepare_muon_updates()
        self.optimizer.step()

        if self.grad_acc_dtype is not torch.float32:
            for param_partition in self.fp32_groups_flat_partition:
                param_partition.grad = None

        # We need to link optimizer state after the first step() call
        self._lazy_init_hp_params_optimizer_state()

        self.update_lp_params()

        self.clear_hp_grads()

    @torch.no_grad()
    def _prepare_muon_updates(self):
        """Orthogonalize whole matrices after reduction and global clipping.

        Persistent momentum has the same partition layout as the master weights.
        One all-to-all exchanges only the pieces of split matrices needed by
        another owner. Full-matrix workspace is then allocated one matrix at a
        time, and only the local intersection is committed.
        """
        from deepspeed.runtime.zero.muon.original_muon import muon_update

        for group_index, group in enumerate(self.optimizer.param_groups):
            if not group.get('use_muon', False):
                continue
            partition = self.fp32_groups_flat_partition[group_index]
            state = self.optimizer.state[partition]
            if 'momentum_buffer' not in state:
                state['momentum_buffer'] = torch.zeros_like(partition)
            committed = state['momentum_buffer']
            process_group = self.real_dp_process_group[group_index]
            partition_size = partition.numel()
            layout = self._muon_exchange_layouts[group_index]
            received = committed.new_empty(sum(layout['output_split_sizes']))
            if layout['has_split_matrix']:
                send = committed.new_empty(sum(layout['input_split_sizes']))
                send_offset = 0
                for local_offset, length in layout['send_ranges']:
                    send.narrow(0, send_offset, length).copy_(committed.narrow(0, local_offset, length))
                    send_offset += length
                dist.all_to_all_single(received,
                                       send,
                                       output_split_sizes=layout['output_split_sizes'],
                                       input_split_sizes=layout['input_split_sizes'],
                                       group=process_group)

            received_by_matrix = {}
            for recv_offset, param_index, matrix_offset, length in layout['recv_ranges']:
                received_by_matrix.setdefault(param_index, []).append((recv_offset, matrix_offset, length))

            params = self.bf16_groups[group_index]
            gradients = self.fp32_groups_gradients[group_index]
            for param_index, local_offset, matrix_offset, length, is_split in layout['local_matrices']:
                param = params[param_index]
                validate_muon_tp_replicated_param(param)
                if is_split:
                    momentum = committed.new_empty(param.numel())
                    momentum.narrow(0, matrix_offset, length).copy_(committed.narrow(0, local_offset, length))
                    for recv_offset, remote_matrix_offset, remote_length in received_by_matrix[param_index]:
                        momentum.narrow(0, remote_matrix_offset,
                                        remote_length).copy_(received.narrow(0, recv_offset, remote_length))
                else:
                    momentum = committed.narrow(0, local_offset, length)
                update = muon_update(gradients[param_index].view(param.shape).clone(),
                                     momentum.view(param.shape),
                                     beta=group['momentum'],
                                     ns_method=group.get('ns_method', 'gram'),
                                     num_heads=getattr(param, 'muon_num_heads', None))
                partition.grad.narrow(0, local_offset,
                                      length).copy_(update.reshape(-1).narrow(0, matrix_offset, length))
                committed.narrow(0, local_offset, length).copy_(momentum.narrow(0, matrix_offset, length))
            # Alignment padding must never become optimizer state or an update.
            total_numel = sum(param.numel() for param in params)
            rank = dist.get_rank(group=process_group)
            padding_start = max(0, min(partition_size, total_numel - rank * partition_size))
            partition.grad[padding_start:].zero_()
            committed[padding_start:].zero_()

    def backward_prologue(self):
        self.clear_lp_grads()

    def backward_epilogue(self, update_hp_grads=True, clear_lp_grads=False, **bwd_kwargs):
        if update_hp_grads:
            self.update_hp_grads(clear_lp_grads=clear_lp_grads)

    @torch.no_grad()
    def _update_hp_grad(self, lp, group_idx, param_idx, clear_lp_grads):
        if lp.grad is None:
            return

        if self.autoep_folding_tp_group is not None and getattr(lp, "ds_grad_is_ready", True):
            apply_folding_correction_to_grad_buffer(self.autoep_folding_spec,
                                                    lp,
                                                    lp.grad,
                                                    tp_group=self.autoep_folding_tp_group,
                                                    param_name=self.param_names.get(lp))

        hp_grad = self.fp32_groups_gradients[group_idx][param_idx]
        assert hp_grad is not None, \
            f'high precision param has no gradient, lp param_id = {id(lp)} group_info = [{group_idx}][{param_idx}]'

        hp_grad.data.add_(lp.grad.data.to(hp_grad.dtype).view(hp_grad.shape))
        lp._hp_grad = hp_grad
        self.fp32_groups_has_gradients[group_idx][param_idx] = True

        # clear gradients
        if clear_lp_grads:
            lp.grad.zero_()

    @torch.no_grad()
    def update_hp_grads(self, clear_lp_grads=False):
        if self.immediate_grad_update:
            return

        for i, group in enumerate(self.bf16_groups):
            for j, lp in enumerate(group):
                self._update_hp_grad(lp, i, j, clear_lp_grads)

    @torch.no_grad()
    def get_grads_for_reduction(self):
        if self.has_moe_layers:
            return self.non_expert_gradients, self.expert_gradients
        return self.non_expert_gradients, {}

    @torch.no_grad()
    def get_grads_for_norm(self, for_clipping=False):
        """
        Returns:
            tuple[list[Tensor], dict[ep_name, List[Tensor]] | list:
            If for_clipping, return all gradients.
            Otherwise, separate and return dict of expert_grad and list of non_expert_grad
        """
        # (grads, expert_group_name)
        expert_grads_for_norm = {}

        # grads
        non_expert_grads_for_norm = []
        all_grads_for_clip = []

        tensor_mp_rank = bwc_tensor_model_parallel_rank(mpu=self.mpu)
        assert len(self.bf16_groups) == len(self.optimizer.param_groups)
        for i, group in enumerate(self.bf16_groups):
            for j, lp in enumerate(group):
                if not for_clipping:
                    if hasattr(lp, PIPE_REPLICATED) and lp.ds_pipe_replicated:
                        continue

                    # skip duplicated parameters. perform norm only on cards with tp_rank=0.
                    # non-duplicated parameters include:
                    # - Parameters with tp: Use allreducesum of mp_group.
                    # - Moe Parameters with ep: Use allreducesum of ep_group.
                    if not (tensor_mp_rank == 0 or is_model_parallel_parameter(lp) or is_moe_param(lp)):
                        continue

                if not self.fp32_groups_has_gradients[i][j]:
                    continue
                if not for_clipping:
                    grad_tensor = self.fp32_groups_gradients[i][j]
                    norm_slices, excluded_slices = split_tp_replicated_tensor(grad_tensor, lp, tensor_mp_rank)
                    sentinel = nonfinite_sentinel_for_slices(excluded_slices,
                                                             dtype=torch.float32,
                                                             device=grad_tensor.device)
                    if sentinel is not None:
                        norm_slices = [*norm_slices, sentinel]
                    param_group = self.optimizer.param_groups[i]
                    if self.has_moe_layers and is_moe_param_group(param_group):
                        if param_group['name'] not in expert_grads_for_norm:
                            expert_grads_for_norm[param_group['name']] = []
                        expert_grads_for_norm[param_group['name']].extend(norm_slices)
                    else:
                        non_expert_grads_for_norm.extend(norm_slices)
                else:
                    all_grads_for_clip.append(self.fp32_groups_gradients[i][j])
        if not for_clipping:
            return non_expert_grads_for_norm, expert_grads_for_norm
        return all_grads_for_clip

    @torch.no_grad()
    def update_lp_params(self):
        for i, (bf16_partitions,
                fp32_partition) in enumerate(zip(self.bf16_partitioned_groups, self.fp32_groups_flat_partition)):
            partition_id = dist.get_rank(group=self.real_dp_process_group[i])
            bf16_partitions[partition_id].copy_(fp32_partition)

        all_gather_dp_groups(groups_flat=self.bf16_groups_flat,
                             partitioned_param_groups=self.bf16_partitioned_groups,
                             dp_process_group=self.real_dp_process_group,
                             start_alignment_factor=self.nccl_start_alignment_factor,
                             allgather_bucket_size=self.allgather_bucket_size)

    def clear_hp_grads(self):
        for flat_gradients in self.fp32_groups_gradients_flat:
            flat_gradients.zero_()

        for i, group in enumerate(self.fp32_groups_gradients):
            self.fp32_groups_has_gradients[i] = [False] * len(group)

    def clear_lp_grads(self, set_to_none=False):
        zero_grads_list = []
        for group in self.bf16_groups:
            for param in group:
                if set_to_none:
                    param.grad = None
                elif param.grad is not None:
                    if param.grad.grad_fn is not None:
                        param.grad.detach_()
                    zero_grads_list.append(param.grad)
        if not set_to_none and len(zero_grads_list) > 0:
            torch._foreach_zero_(zero_grads_list)

    def zero_grad(self, set_to_none=True):
        self.clear_lp_grads(set_to_none)
        self.clear_hp_grads()

    def state_dict(self):
        state_dict = {}
        state_dict[CLIP_GRAD] = self.clip_grad
        state_dict[BASE_OPTIMIZER_STATE] = self.optimizer.state_dict()
        state_dict[SINGLE_PARTITION_OF_FP32_GROUPS] = self.fp32_groups_flat_partition
        state_dict[GROUP_PADDINGS] = self.group_paddings
        state_dict[PARTITION_COUNT] = self.partition_count
        state_dict[DS_VERSION] = version
        state_dict[PARAM_SLICE_MAPPINGS] = self._param_slice_mappings

        autotp_uc_info = self._get_universal_checkpoint_info()
        if autotp_uc_info is not None:
            state_dict[UNIVERSAL_CHECKPOINT_INFO] = autotp_uc_info

        return state_dict

    # Restore base optimizer fp32 weights bfloat16 weights
    def _restore_from_bit16_weights(self):
        for i, (bf16_partitions,
                fp32_partition) in enumerate(zip(self.bf16_partitioned_groups, self.fp32_groups_flat_partition)):
            partition_id = dist.get_rank(group=self.real_dp_process_group[i])
            fp32_partition.data.copy_(bf16_partitions[partition_id].data)

    def refresh_fp32_params(self):
        self._restore_from_bit16_weights()

    def load_state_dict(self,
                        state_dict_list,
                        checkpoint_folder=None,
                        load_optimizer_states=True,
                        load_from_fp32_weights=False,
                        load_serial=None,
                        param_shapes=None):
        if checkpoint_folder:
            self._load_universal_checkpoint(checkpoint_folder, load_optimizer_states, load_from_fp32_weights)
        else:
            self._load_legacy_checkpoint(state_dict_list, load_optimizer_states, load_from_fp32_weights)

    def _load_legacy_checkpoint(self, state_dict_list, load_optimizer_states=True, load_from_fp32_weights=False):

        dp_rank = dist.get_rank(group=self.dp_process_group)
        current_rank_sd = state_dict_list[dp_rank]

        ckpt_version = current_rank_sd.get(DS_VERSION, False)
        assert ckpt_version, "Empty ds_version in checkpoint, not clear how to proceed"
        ckpt_version = pkg_version.parse(ckpt_version)

        if load_optimizer_states:
            self.clip_grad = current_rank_sd.get(CLIP_GRAD, self.clip_grad)
            self.optimizer.load_state_dict(current_rank_sd[BASE_OPTIMIZER_STATE])

        if load_from_fp32_weights:
            for current, saved in zip(self.fp32_groups_flat_partition,
                                      current_rank_sd[SINGLE_PARTITION_OF_FP32_GROUPS]):
                src_tensor = _get_padded_tensor(saved, current.numel())
                current.data.copy_(src_tensor.data)
        else:
            self._restore_from_bit16_weights()

        if load_optimizer_states:
            self._link_all_hp_params()
            self._relink_hp_params_optimizer_state()

    def _load_universal_checkpoint(self, checkpoint_folder, load_optimizer_states, load_from_fp32_weights):
        self.load_hp_checkpoint_state_from_checkpoint_dir("bf16_groups",
                                                          checkpoint_folder,
                                                          load_optimizer_states=load_optimizer_states)

    def _load_global_state(self, sd):
        pass

    @property
    def param_groups(self):
        """Forward the wrapped optimizer's parameters."""
        return self.optimizer.param_groups

    @property
    def state(self):
        """Forward the wrapped optimizer's states."""
        return self.optimizer.state

    def accumulate_hp_grads_and_remove_lp(self, lp_param, group_idx, param_idx):
        assert self.immediate_grad_update
        self._update_hp_grad(lp_param, group_idx, param_idx, clear_lp_grads=False)
        # The high-precision buffer now holds this gradient; reduction, clipping and the step all read it
        # there. Keeping the low-precision copy until the step leaves every parameter's gradient alive twice
        # through the end of backward, and zeroing it instead frees nothing.
        # The correction marker belongs to the low-precision gradient being released.
        clear_autoep_folding_gradient_corrected(lp_param)
        lp_param.grad = None

    def create_grad_acc_hooks(self):
        for i, param_group in enumerate(self.bf16_groups):
            for j, param in enumerate(param_group):
                if param.requires_grad:

                    def wrapper(param, i, j):

                        def accumulate_hp_grads_and_remove_lp(*notneeded):
                            self.accumulate_hp_grads_and_remove_lp(param, i, j)

                        self._grad_acc_hooks.append(register_grad_hook(param, accumulate_hp_grads_and_remove_lp))

                    wrapper(param, i, j)


def _get_padded_tensor(src_tensor, size):
    if src_tensor.numel() >= size:
        return src_tensor
    padded_tensor = torch.zeros(size, dtype=src_tensor.dtype, device=src_tensor.device)
    slice_tensor = torch.narrow(padded_tensor, 0, 0, src_tensor.numel())
    slice_tensor.data.copy_(src_tensor.data)
    return padded_tensor
