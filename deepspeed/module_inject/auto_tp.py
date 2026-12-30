# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

# Automatic Tensor Parallelism
import dataclasses
import logging
import re

from torch import nn
from .replace_policy import replace_policies
from typing import Optional
import torch
from deepspeed import comm as dist
from .layers import *
from deepspeed.accelerator import get_accelerator
from .fusedqkv_utils import (require_tp_fused_qkvw, replicates_kv_block, is_replicated_kv_attention,
                             replicated_kv_group_count, replicated_kv_shard_heads, replicated_kv_shard_meta)
from deepspeed.module_inject.tp_shard import (AutoTPMeta, get_shard_size, get_shard_size_list, _MODULE_KV_HEAD_ATTRS)
from deepspeed.utils import groups
from deepspeed.utils.logging import log_dist, print_dist
from deepspeed.module_inject.layers import DS_TENSOR_MODEL_PARALLEL, is_autotp_training_mode
from deepspeed.module_inject.layers import _build_param_uc_restore_meta
from deepspeed.checkpoint.constants import DS_AUTOTP_UC_META
from .autotp_config import TPLayerSpec, AutoTPConfig, PartitionType
from deepspeed.runtime.zero import GatheredParameters
from deepspeed.runtime.zero.utils import is_zero_param

# Module attributes update_mp_params may shard. _SHARDED_KV_HEAD_ATTRS is the subset that must
# stay whole for replicated-K/V attention; keep it a subset of both this list and the broader
# module attribute probe list so a later edit cannot silently drop one side.
_MP_PARAM_ATTRS = ("n_heads", "inner_dim", "num_heads", "num_kv", "num_attention_heads", "num_attn_heads",
                   "all_head_size", "embed_dim", "hidden_size", "num_key_value_heads", "num_kv_heads", "kv_n_heads",
                   "d_model", "num_attention_heads_per_partition", "num_multi_query_groups_per_partition",
                   "hidden_size_per_partition")
_SHARDED_KV_HEAD_ATTRS = ("num_key_value_heads", "num_kv_heads", "kv_n_heads", "num_kv")
assert set(_SHARDED_KV_HEAD_ATTRS) <= set(_MP_PARAM_ATTRS), \
    "_SHARDED_KV_HEAD_ATTRS must be a subset of _MP_PARAM_ATTRS"
assert set(_SHARDED_KV_HEAD_ATTRS) <= set(_MODULE_KV_HEAD_ATTRS), \
    "_SHARDED_KV_HEAD_ATTRS must be a subset of _MODULE_KV_HEAD_ATTRS"

# Per-head query/key norms: whole on every rank, applied to the rank's own heads (Persimmon's q_layernorm).
_PER_HEAD_QK_NORM = re.compile(r"\.(self_attn|attention|attn)\.(q|k)_(layer)?norm\.(weight|bias)$")


def move(tensor, device, copy=True):
    if tensor.is_meta:
        return torch.empty_like(tensor, device=device)
    else:
        # Using new tensors help in freeing memory (after split for example) was done before by calling clone().
        # Using copy=True instead of clone() will help in case of cpu --> cpu.
        # Otherwise to() will not create a new copy for the view of the full tensor, and it will not be de-referenced.
        return tensor.to(device, copy=copy)


class ReplaceWithTensorSlicing:

    def __init__(self, mp_group=None, mp_size=1, out_dim=1, in_dim=0):
        if mp_group is not None:
            self.gpu_index = dist.get_rank(group=mp_group)
        else:
            self.gpu_index = 0
        self.out_dim = out_dim
        self.in_dim = in_dim
        self.mp_size = mp_size

    def merge_assert(self, dim1, dim2):
        assert dim1 > dim2, \
            'Merging tensors is not allowed here! Please use deepspeed load_checkpoint\
            for merging your checkpoints before replacing the transformer layer with\
            inference-kernels'

    def strided_copy(self,
                     dst: Optional[torch.Tensor],
                     src: Optional[torch.Tensor],
                     num_splits: int,
                     int8: bool = False,
                     allocate_tensor: bool = False):
        if src is None:
            return src
        src_shape = src.shape
        dst_shape = dst.shape

        outer_dim = 0 if int8 else -1

        if allocate_tensor:
            dst = torch.empty_like(dst)

        src_split = torch.split(src.data, src.shape[outer_dim] // num_splits, dim=outer_dim)
        if (len(src_shape) == 2 and len(dst_shape) == 2):
            if src_shape[outer_dim] == dst_shape[self.out_dim]:
                try:
                    dst = dst.reshape(-1).data.copy_(src.data.reshape(-1)).reshape(src.shape)
                except (RuntimeError, ValueError, TypeError):
                    print(dst.shape, src.shape)
                    exit()
                dst = torch.nn.parameter.Parameter(dst, requires_grad=False)
                if hasattr(src, 'scale'):
                    dst.scale = src.scale
                return dst
            self.merge_assert(src_shape[outer_dim], dst_shape[self.out_dim])
            qkv_size = dst_shape[self.out_dim] // num_splits
            qkv_split = [torch.split(src_s, qkv_size, dim=outer_dim) for src_s in src_split]
            weight_split = [
                torch.cat([qkv_s[i] for qkv_s in qkv_split], axis=outer_dim) for i in range(len(qkv_split[0]))
            ]
            dst = dst.reshape(-1).data.copy_(weight_split[self.gpu_index].contiguous().reshape(-1)).reshape(
                weight_split[self.gpu_index].shape)
        else:
            if src_shape[0] == dst_shape[0]:
                return torch.nn.parameter.Parameter(src)
            qkv_size = dst_shape[0] // num_splits
            qkv_split = [torch.split(src_s, qkv_size, dim=0) for src_s in src_split]
            bias_split = [torch.cat([qkv_s[i] for qkv_s in qkv_split], axis=0) for i in range(len(qkv_split[0]))]
            dst.data.copy_(bias_split[self.gpu_index].contiguous())

        dst = torch.nn.parameter.Parameter(dst, requires_grad=False)
        if hasattr(src, 'scale'):
            dst.scale = src.scale
        return dst

    def copy(self, dst, src, int8=False, allocate_tensor=False):
        if src is None:
            return src
        assert not dst.data.is_meta  # the torch.Tensor.copy_ method used below will silently fail on meta tensors
        if allocate_tensor:
            dst = torch.empty_like(dst)
        outer_dim = 0 if int8 else 1
        inner_dim = 1 if int8 else 0
        src_shape = src.shape
        dst_shape = dst.shape
        if (len(src_shape) == 2 and len(dst_shape) == 2):

            if src_shape[inner_dim] == dst_shape[self.in_dim] and src_shape[outer_dim] == dst_shape[self.out_dim]:
                dst = dst.reshape(-1).data.copy_(src.data.reshape(-1)).reshape(src.shape)
            else:
                if src_shape[inner_dim] != dst_shape[self.in_dim]:
                    self.merge_assert(src_shape[inner_dim], dst_shape[self.in_dim])
                    dst.data.copy_(src[:, self.gpu_index * dst_shape[self.in_dim]: (self.gpu_index + 1) * dst_shape[self.in_dim]] if inner_dim == 1 else \
                                   src[self.gpu_index * dst_shape[self.in_dim]: (self.gpu_index + 1) * dst_shape[self.in_dim], :])
                else:
                    self.merge_assert(src_shape[outer_dim], dst_shape[self.out_dim])
                    dst.data.copy_(src[:, self.gpu_index * dst_shape[self.out_dim]: (self.gpu_index + 1) * dst_shape[self.out_dim]] if outer_dim == 1 else \
                                   src[self.gpu_index * dst_shape[self.out_dim]: (self.gpu_index + 1) * dst_shape[self.out_dim], :])
        else:
            if src_shape[0] == dst_shape[0]:
                dst = src if src.dtype == dst.dtype else dst.data.copy_(src)
            else:
                dst.data.copy_(src[self.gpu_index * dst_shape[-1]:(self.gpu_index + 1) * dst_shape[-1]])
        dst = torch.nn.parameter.Parameter(dst, requires_grad=False)
        if hasattr(src, 'scale'):
            dst.scale = src.scale
        return dst


class Loading():

    def is_load_module(module):
        load_layers = [nn.Linear, nn.Embedding, nn.LayerNorm]
        load_layer_names = [
            "LPLayerNorm", "SharedEmbedding", "OPTLearnedPositionalEmbedding", "LlamaRMSNorm", "FalconLinear",
            "MistralRMSNorm", "T5LayerNorm", "MixtralRMSNorm", "Phi3RotaryEmbedding", "Phi3SuScaledRotaryEmbedding",
            "Phi3RMSNorm", "YuanRMSNorm", "YuanRotaryEmbedding", "Phi3LongRoPEScaledRotaryEmbedding", "Qwen2RMSNorm",
            "Qwen3RMSNorm", "Qwen3MoeRMSNorm", "Qwen3_5RMSNorm", "Qwen3_5RMSNormGated", "Qwen3_5MoeRMSNorm",
            "Qwen3_5MoeRMSNormGated", "DeepseekV2RMSNorm", "DeepseekV3RMSNorm", "DeepseekV2YarnRotaryEmbedding",
            "DeepseekV3YarnRotaryEmbedding", "MoEGate"
        ]
        return module.__class__ in load_layers or module._get_name() in load_layer_names

    def load_unlisted_affine_leaf(module, state_dict, prefix):
        # Load plain 1-D affine parameters without changing the existing whitelist
        # or the caller's handling of a shard that does not contain this module.
        weight = module._parameters.get('weight')
        if (weight is None or torch.nn.parameter.is_lazy(weight) or weight.ndim != 1
                or next(module.children(), None) is not None):
            return
        if any(name not in ('weight', 'bias') and param is not None for name, param in module._parameters.items()):
            return
        bias = getattr(module, 'bias', None)
        if bias is not None and (module._parameters.get('bias') is not bias or torch.nn.parameter.is_lazy(bias)
                                 or bias.shape != weight.shape):
            return

        # Use exact keys: weight and bias need not be stored in the same shard.
        for name, param in (('weight', weight), ('bias', bias)):
            if param is None or not param.is_meta:
                continue
            value = state_dict.get(prefix + name)
            if isinstance(value, torch.Tensor) and value.shape == param.shape:
                value = value.detach().to(device='cpu', dtype=param.dtype, copy=True)
                setattr(module, name, nn.Parameter(value, requires_grad=param.requires_grad))

    def load_buffer(module, state_dict, prefix):
        for name in module._buffers.keys():
            if module._buffers[name].data.is_meta:
                module._buffers[name] = torch.nn.parameter.Parameter(
                    data=torch.empty_like(module._buffers[name].data, device="cpu"),
                    requires_grad=module._buffers[name].data.requires_grad)
            if prefix + name in state_dict.keys():
                module._buffers[name].data.copy_(state_dict[prefix + name])

    def load(module, state_dict, prefix, mp_group=None):
        mp_replace = ReplaceWithTensorSlicing(mp_group=mp_group)
        if hasattr(module, 'weight'):
            if module.weight.data.is_meta:
                # meta tensor cannot be casted or copied to, so we need to replace it with a normal tensor here
                module.weight = torch.nn.parameter.Parameter(data=torch.empty_like(module.weight.data, device="cpu"),
                                                             requires_grad=module.weight.data.requires_grad)
                if 'query_key_value' in prefix:
                    module.weight = mp_replace.strided_copy(module.weight.data,
                                                            state_dict[prefix + 'weight'],
                                                            num_splits=3)
                else:
                    module.weight = mp_replace.copy(module.weight.data, state_dict[prefix + 'weight'])
        else:
            if hasattr(module, 'norm') and hasattr(module.norm, 'weight'):
                if module.norm.weight.data.is_meta:
                    # meta tensor cannot be casted or copied to, so we need to replace it with a normal tensor here
                    module.norm.weight = torch.nn.parameter.Parameter(
                        data=torch.empty_like(module.norm.weight.data, device="cpu"),
                        requires_grad=module.norm.weight.data.requires_grad)
                module.norm.weight = mp_replace.copy(module.norm.weight.data, state_dict[prefix + 'weight'])

        if prefix + 'bias' in state_dict.keys():
            if hasattr(module, 'bias'):
                if module.bias.data.is_meta:
                    # meta tensor cannot be casted or copied to, so we need to replace it with a normal tensor here
                    module.bias = torch.nn.parameter.Parameter(data=torch.empty_like(module.bias.data, device="cpu"),
                                                               requires_grad=module.bias.data.requires_grad)
                module.bias = mp_replace.copy(module.bias, state_dict[prefix + 'bias'])
            else:
                if hasattr(module, 'norm') and hasattr(module.norm, 'bias'):
                    if module.norm.bias.data.is_meta:
                        # meta tensor cannot be casted or copied to, so we need to replace it with a normal tensor here
                        module.norm.bias = torch.nn.parameter.Parameter(
                            data=torch.empty_like(module.norm.bias.data, device="cpu"),
                            requires_grad=module.norm.bias.data.requires_grad)
                    module.norm.bias = mp_replace.copy(module.norm.bias, state_dict[prefix + 'bias'])


def _weight_ndim(weight):
    """Number of dimensions of a layer's weight. A weight partitioned by ``deepspeed.zero.Init``
    holds an empty 1-D placeholder, so its original shape, ``ds_shape``, is used instead."""
    ds_shape = getattr(weight, "ds_shape", None)
    if ds_shape is not None:
        return len(ds_shape)
    return getattr(weight, "dim", lambda: 0)()


class AutoTP():

    def __init__(self,
                 module,
                 all_reduce_linears,
                 prefix,
                 state_dict,
                 linear_layer_setting,
                 orig_layer_impl,
                 keep_module_on_host=False,
                 partition_config: Optional[AutoTPConfig] = None,
                 vocab_parallel_lm_head=False,
                 model_config=None,
                 tp_grain_size: int = 1,
                 training_mode: Optional[bool] = None):
        self.module = module
        self.all_reduce_linears = all_reduce_linears
        self.prefix = prefix
        self.state_dict = state_dict

        self.mp_size = None
        self.mp_group = None
        self.partition_config = partition_config
        # Per-model TP metadata threaded through every layer / helper so each AutoTP instance
        # shards by its own model's kv-head / grain values and keeps its own training mode.
        # None is kept in the layers so they keep following set_autotp_mode, as before.
        self.tp_meta = AutoTPMeta.from_model_config(model_config, tp_grain_size, training=training_mode)
        self._replicates_kv_block = replicates_kv_block(self.module)
        if self.partition_config is not None and any(
                is_replicated_kv_attention(child, self._replicates_kv_block) for child in self.module.modules()):
            # update_mp_params still uses model-wide head counts here, which would leave
            # ranks without query rows with empty attention attributes.
            raise NotImplementedError("AutoTP does not support an explicit partition_config for replicated-K/V "
                                      "attention yet; remove partition_config to use the query-head heuristic.")
        if self.partition_config is None:
            # Replicated-K/V layouts keep the whole K/V block on every rank, so shard by
            # query heads; K/V head attributes stay whole. This assumes one replicated-K/V
            # layout per model.
            self.tp_meta = replicated_kv_shard_meta(self.tp_meta, self._replicates_kv_block)
        self.linear_layer_setting = linear_layer_setting
        self.orig_layer_impl = orig_layer_impl
        self.linear_policies = None
        self.conv_linear_layer = False
        self.vocab_parallel_lm_head = vocab_parallel_lm_head
        self._training_mode = training_mode
        self._vocab_parallel_lm_head_candidate = None
        # A tied vocab-parallel lm_head shares its embed_tokens/wte weight with a
        # VocabParallelEmbedding built from the same shard, so the generic embedding-slicing
        # path (_slice_embedding, which shards a different, hidden dimension) must leave those
        # specific embedding modules alone; _create_vocab_parallel_layer replaces them instead.
        self._tied_vocab_parallel_embedding_ids = set()
        if self.vocab_parallel_lm_head:
            embedding_modules_by_weight_id = {}
            for module in self.module.modules():
                if isinstance(module, nn.Embedding) and hasattr(module, "weight"):
                    embedding_modules_by_weight_id.setdefault(id(module.weight), []).append(module)
            for name, module in self.module.named_modules():
                if not self._is_vocab_parallel_lm_head(module, name):
                    continue
                for tied_embedding in embedding_modules_by_weight_id.get(id(module.weight), []):
                    self._tied_vocab_parallel_embedding_ids.add(id(tied_embedding))
        # Snapshot weight ties from the original model: once an earlier sibling such as a tied
        # embedding is sliced, its new Parameter no longer aliases the head's weight, so a check
        # made during the replacement walk would miss the tie and silently break it.
        self._tied_weight_partners = self._find_tied_weight_partners()
        # Embeddings tied to a row-parallel training output head are replaced by
        # _create_row_parallel_layer with a HiddenParallelEmbedding sharing the head's shard, so
        # _slice_embedding must leave them alone for the same reason as the vocab-parallel case.
        self._tied_row_parallel_embedding_ids = self._find_tied_row_parallel_embedding_ids()
        self._gathered_column_tie_fallbacks_configured = False
        self._tied_gathered_column_module_names = set()
        TensorParallel_Layer.set_keep_module_on_host(keep_module_on_host)
        # The parameters _gather_zero3_params replaced, for the engine to re-point a caller's optimizer.
        from deepspeed.module_inject.auto_ep_layer import ReplacementSourceMap
        self.replacement_sources = ReplacementSourceMap()

    def in_module_list(module, module_list):
        for item in module_list:
            if type(item).__name__ == type(module).__name__:
                return True
        return False

    def get_module_list(model):
        mlist = []
        for child in model.children():
            if isinstance(child, nn.ModuleList):
                for module in child.children():
                    if not mlist:
                        mlist = [module]
                    elif not AutoTP.in_module_list(module, mlist):
                        mlist = mlist + [module]
            else:
                mlist = mlist + AutoTP.get_module_list(child)
        return mlist

    def supported(model):
        unsupported = ['deberta', 'flaubert', 'fsmt', 'gpt2', 'led', 'longformer', 'xlm', 'xlnet']
        model = str(model)
        key = re.search(r": (.*?)Model", model)
        if key is None:
            key = re.search(r": (.*?)Stack", model)
        if key is None:
            key = re.match(r"(.*?)Model", model)
        assert key is not None, "Not able to determine model policy automatically. Please provide policy."
        if key.group(1).lower() in unsupported:
            return False
        return True

    def get_layers(parent, module):
        layer_list = []
        for key, submodule in module._modules.items():
            if isinstance(submodule, nn.Linear):
                layer_list = layer_list + [parent + "." + key]
            elif isinstance(submodule, nn.LayerNorm) or key == 'LayerNorm' or key == 'layer_norm':
                layer_list = layer_list + ["ln"]
            else:
                layer_list = layer_list + AutoTP.get_layers(key, submodule)
        return layer_list

    def update_policy_list(policy_list, new_module, new_gems):
        if len(policy_list):
            for i, policy in enumerate(policy_list):
                # if module already exists in policy, combine gems and remove duplicates
                if policy[0] == type(new_module):
                    new_gems = set(new_gems + policy[1])
                    policy_list[i] = tuple([type(new_module), new_gems])
                    return policy_list
        policy_list.append(tuple([type(new_module), new_gems]))
        return policy_list

    def kernel_supported(module_list):
        policy = []
        for plcy in replace_policies:
            # instantiate a throw-away policy in order to populate the _orig_layer_class
            _ = plcy(None)
            if isinstance(plcy._orig_layer_class, list):
                for orig_layer_class in plcy._orig_layer_class:
                    policy.append(orig_layer_class)
            elif plcy._orig_layer_class is not None:
                policy.append(plcy._orig_layer_class)
        for child in module_list:
            if child.__class__ in policy:
                return True
        return False

    def tp_parser(model):
        policy_list = []
        module_list = []
        layer_list = []
        gem_list = []

        module_list = AutoTP.get_module_list(model)
        assert AutoTP.supported(model), "AutoTP not supported for model. Please use kernel injection since container policy for model exists." \
        if AutoTP.kernel_supported(module_list) else "AutoTP not supported for model. Please provide policy."
        norm_layer_name_list = ['LayerNorm', 'layer_norm', 'ln_1', 'ln_2']
        #ln_1 , ln_2 for Qwen
        for module in module_list:
            for key, submodule in module._modules.items():
                if isinstance(submodule, nn.Linear):
                    layer_list = layer_list + ["." + key]
                elif isinstance(submodule, nn.LayerNorm) or key in norm_layer_name_list:
                    layer_list = layer_list + ["ln"]
                else:
                    layer_list = layer_list + AutoTP.get_layers(key, submodule)
            for i, layer in enumerate(layer_list):
                if layer == 'ln':
                    if layer_list[i - 1] != 'ln':
                        gem_list = gem_list + [layer_list[i - 1]]
                elif 'out_proj' in layer:
                    gem_list = gem_list + [layer]
                elif 'o_proj' in layer:
                    gem_list = gem_list + [layer]
                elif 'down_proj' in layer:
                    gem_list = gem_list + [layer]
                elif 'attention.dense' in layer and 'GPTNeoX' in str(model):
                    gem_list = gem_list + [layer]
                elif 'self_attention.dense' in layer and 'falcon' in str(
                        type(module)):  # this is a hack to get the right linear layer for this model!
                    gem_list = gem_list + [layer]
                # Mixtral-7x8b used w2*act(w1*w3) linear. need to replace w2 to linearallreduce.
                elif 'w2' in layer and 'Mixtral' in str(type(module)):
                    gem_list = gem_list + [layer]
                elif 'self_attn.dense' in layer and 'Phi' in str(type(module)):
                    gem_list = gem_list + [layer]
                elif 'self_attention.dense' in layer and 'ChatGLM' in str(model):
                    gem_list = gem_list + [layer]
                elif 'dense_4h_to_h' in layer and 'ChatGLM' in str(model):
                    gem_list = gem_list + [layer]

            layer_list = []
            if gem_list != []:
                gem_list = list(set(gem_list))
                policy_list = AutoTP.update_policy_list(policy_list, module, gem_list)
                gem_list = []
        assert len(policy_list), "AutoTP not supported for model. Please use kernel injection since container policy for model exists." \
        if AutoTP.kernel_supported(module_list) else "Not able to determine model policy automatically. Please provide policy."
        return policy_list

    @property
    def training_mode(self):
        # None follows the process-wide AutoTP mode at the time of use, so a set_autotp_mode call
        # between construction and set_tensor_parallel_config still routes to the training group.
        if self._training_mode is None:
            return is_autotp_training_mode()
        return self._training_mode

    def set_tensor_parallel_config(self, mp_size, mp_group):

        if self.training_mode:
            # An engine with groups of its own (#9081) passes them; otherwise use the process-wide ones.
            if mp_group is None:
                self.mp_group = groups.get_tensor_model_parallel_group()
                self.mp_size = groups.get_tensor_model_parallel_world_size()
            else:
                self.mp_group = mp_group
                self.mp_size = dist.get_world_size(group=mp_group)
        else:
            self.mp_size = mp_size
            self.mp_group = mp_group

        self._validate_replicated_kv_tp_width()

    def _validate_replicated_kv_tp_width(self):
        """Reject a replicated-K/V layout sharded across more ranks than query heads.

        Runs after custom config, HF tp_plan, or heuristic AutoTP has been chosen.
        """
        if self.partition_config is not None or not self._replicates_kv_block:
            return
        shard_heads = replicated_kv_shard_heads(self.tp_meta, self._replicates_kv_block)
        if shard_heads is not None and self.mp_size > shard_heads:
            # A rank beyond the query heads has no query rows and an empty output projection.
            raise RuntimeError(f"AutoTP cannot shard this replicated key/value attention across {self.mp_size} ranks: "
                               f"the model has {shard_heads} query heads, so at least one rank would hold "
                               f"no query rows and an empty attention output projection. Reduce "
                               f"tensor_parallel.autotp_size to at most the query head count.")

    def _replace(self, child, name, conv_linear_layer):
        # This function should clearly define the routing rules for specific layers
        # and avoid any complex shard-related logic.
        if getattr(child, "replaced", False) == True:
            return
        if isinstance(child, TensorParallel_Layer):
            return child

        # Skip AutoEP-managed modules (expert weights are EP-sharded, not TP-sharded)
        if getattr(child, "_is_autoep_layer", False):
            return child

        if self._is_vocab_parallel_lm_head(child, name):
            return self._create_vocab_parallel_layer(child, name)

        weight_shape = child.weight.shape
        mp_replace = ReplaceWithTensorSlicing(mp_group=self.mp_group)

        # If partition_config is provided, use the new configurable API
        if self.partition_config is not None:
            return self._replace_with_config(child, name)

        # For TP layer skip, e.g., MoE gate, deepseek low rank layer skip
        if "mlp.gate" == name or "q_a_proj" in name or "kv_a_proj_with_mqa" in name or name == "block_sparse_moe.gate" or (
            ('mlp.shared_expert_gate' == name or 'mlp.gate' == name) and 'qwen2_moe' in str(type(self.module))):
            return child
        self._gather_zero3_params(child)
        # For Yuan model
        if 'Yuan' in str(self.module):
            if 'v_proj' in name:
                return Yuan_LinearLayer(child, self.mp_group, tp_meta=self.tp_meta)

            elif 'o_proj' in name:
                return Yuan_LinearAllreduce(child, self.mp_group, tp_meta=self.tp_meta)

        # For MLP including chunk layer.
        if 'gate_up_proj' in name or ('dense_h_to_4h' in name and 'GLM' in str(self.module)):
            return GateUpPack_LinearLayer(child, self.mp_group, tp_meta=self.tp_meta)
            # For Arctic model, bypass to all_reduce replacement for w2 weights
        arctic_w2_all_reduce_linear = False
        if 'Arctic' in str(self.module) and 'w2' in name:
            arctic_w2_all_reduce_linear = True
        # For MoE MLP model, e.g., deepseek and jamba
        down_proj = False
        if 'down_proj' in name:
            down_proj = True
        legacy_lm_head = self._is_lm_head_name(name)
        training_column_lm_head = self.training_mode and legacy_lm_head
        if (name in self.all_reduce_linears or arctic_w2_all_reduce_linear
                or down_proj) and not training_column_lm_head:

            setattr(child, "replaced", True)
            if self.conv_linear_layer:
                return Conv_LinearALlreduce(child, self.mp_group, name=name, tp_meta=self.tp_meta)
            elif legacy_lm_head:
                return LmHeadLinearAllreduce(child, self.mp_group, tp_meta=self.tp_meta)

            return LinearAllreduce(child, self.mp_group, name=name, tp_meta=self.tp_meta)
        else:

            setattr(child, "replaced", True)
            if self.conv_linear_layer:
                conv_LinearLayer(child, self.mp_group, tp_meta=self.tp_meta)
            elif training_column_lm_head:
                return LinearLayer(child, self.mp_group, name=name, gather_output=True, tp_meta=self.tp_meta)
            elif require_tp_fused_qkvw(name, self.mp_size):
                #Check and handle fused qkv for TP
                return fused_LinearLayer(child, self.mp_group, fused_module=self.module, tp_meta=self.tp_meta)

            return LinearLayer(child, self.mp_group, name=name, tp_meta=self.tp_meta)

    def _replace_with_config(self, child, name):
        """
        Replace layer using the new configurable AutoTP API.

        This method uses TPLayerSpec to determine how to partition the layer.
        """
        if getattr(child, "replaced", False) == True:
            return child
        if isinstance(child, TensorParallel_Layer) and child.mp_group is not None and child.tp_world_size > 1:
            # Already sharded, over a group the engine checks against its own. A layer without one, such as
            # LinearLayer.from_weights, holds the full weight and follows the rules.
            return child

        if self._is_vocab_parallel_lm_head(child, name):
            self._warn_overridden_lm_head_spec(name)
            return self._create_vocab_parallel_layer(child, name)

        # Build the full parameter name for pattern matching
        param_name = name + ".weight" if not name.endswith(".weight") else name

        # Find matching spec
        model_type = self._get_model_type()
        spec = self.partition_config.find_matching_spec(param_name, model_type)

        if spec is None:
            # No matching spec found
            if self.partition_config.strict_mode:
                raise ValueError(f"No matching spec for {param_name}")
            # With partition_config, rely only on explicit specs and skip unmatched layers.
            return child

        setattr(child, "replaced", True)

        if spec.partition_type == PartitionType.SKIP:
            return child

        self._gather_zero3_params(child)
        if spec.partition_type == PartitionType.ROW:
            return self._create_row_parallel_layer(child, spec, name)
        else:
            return self._create_column_parallel_layer(child, spec, name)

    def _gather_zero3_params(self, module):
        """Give ``module`` full, ordinary parameters in place of ZeRO-3 partitioned ones.

        Under ``deepspeed.zero.Init`` every rank holds one partition of each weight and an empty
        placeholder as its data, so the tensor-parallel layer would slice the placeholder. Each
        weight is gathered once and replaced by an ordinary parameter holding the full value, which
        the layer then slices to this rank's shard. ZeRO-3 partitions that shard over the
        data-parallel group when it builds its optimizer. The replaced parameters are recorded in
        ``self.replacement_sources`` so the engine can re-point an optimizer built before.
        """
        zero_params = [(name, param) for name, param in module.named_parameters(recurse=False) if is_zero_param(param)]
        if not zero_params:
            return
        with GatheredParameters([param for _, param in zero_params], modifier_rank=None):
            full_values = [(name, param, param.data.clone()) for name, param in zero_params]
        for name, source, value in full_values:
            replacement = nn.Parameter(value, requires_grad=source.requires_grad)
            # Optimizer tags set by deepspeed.set_optimizer_flags before the engine runs AutoTP.
            for attr in ("use_muon", "muon_num_heads"):
                if hasattr(source, attr):
                    setattr(replacement, attr, getattr(source, attr))
            setattr(module, name, replacement)
            # A module tied to this weight (an embedding sharing the output head's weight) must hold the same
            # replacement. Otherwise the tie is broken here, and the tie checks that run after the gather
            # find nothing to protect.
            tied_owners = []
            for other in self.module.modules():
                for other_name, other_param in other.named_parameters(recurse=False, remove_duplicate=False):
                    if other_param is source:
                        tied_owners.append((other, other_name))
            for other, other_name in tied_owners:
                setattr(other, other_name, replacement)
            self.replacement_sources.sources[id(replacement)] = [source]
            self.replacement_sources.discarded.add(id(source))

    def _create_row_parallel_layer(self, module, spec: TPLayerSpec, name: str):
        """Create row-parallel layer (AllReduce after forward)."""
        if self.conv_linear_layer:
            return Conv_LinearALlreduce(module, self.mp_group, name=name, tp_meta=self.tp_meta)
        if self._is_lm_head_name(name):
            if not self.training_mode:
                return LmHeadLinearAllreduce(module, self.mp_group, tp_meta=self.tp_meta)
            if spec.shape is not None or spec.get_partition_dim() != 1:
                raise NotImplementedError(
                    "Row-parallel output-head training requires an unreshaped input-dimension shard.")
            tied_embeddings = []
            if self.mp_size > 1:
                tied_embeddings = self._validate_row_parallel_head_ties(module)
            row_parallel_head = LinearAllreduceWithReplicatedInput(module,
                                                                   self.mp_group,
                                                                   name=name,
                                                                   tp_meta=self.tp_meta)
            self._replace_tied_row_parallel_embeddings(row_parallel_head, tied_embeddings)
            return row_parallel_head

        if spec.shape is not None:
            return SubParamLinearAllreduce(
                module,
                self.mp_group,
                shape=spec.shape,
                partition_dim=spec.get_partition_dim(),
                name=name,
                tp_meta=self.tp_meta,
            )
        return LinearAllreduce(module, self.mp_group, name=name, tp_meta=self.tp_meta)

    def _create_column_parallel_layer(self, module, spec: TPLayerSpec, name: str):
        """Create column-parallel layer (AllReduce in backward)."""
        if self.conv_linear_layer:
            return conv_LinearLayer(module,
                                    self.mp_group,
                                    name=name,
                                    gather_output=spec.gather_output,
                                    tp_meta=self.tp_meta)
        # Only use fused-QKV heuristics when no partition_config is provided.
        if self.partition_config is None and require_tp_fused_qkvw(name, self.mp_size):
            # Check and handle fused qkv for TP
            return fused_LinearLayer(module, self.mp_group, fused_module=self.module, tp_meta=self.tp_meta)
        if spec.shape is not None:
            if spec.gather_output:
                raise NotImplementedError("AutoTP gather_output does not yet support shaped sub-parameter layers.")
            return SubParamLinearLayer(
                module,
                self.mp_group,
                shape=spec.shape,
                partition_dim=spec.get_partition_dim(),
                name=name,
                tp_meta=self.tp_meta,
            )
        return LinearLayer(module, self.mp_group, name=name, gather_output=spec.gather_output, tp_meta=self.tp_meta)

    def _find_tied_weight_partners(self):
        modules_by_weight_id = {}
        for module in self.module.modules():
            weight = module._parameters.get("weight")
            if weight is not None:
                modules_by_weight_id.setdefault(id(weight), []).append(module)
        tied_weight_partners = {}
        for modules in modules_by_weight_id.values():
            if len(modules) < 2:
                continue
            for module in modules:
                tied_weight_partners[id(module)] = [other for other in modules if other is not module]
        return tied_weight_partners

    def _find_tied_row_parallel_embedding_ids(self):
        if not self.training_mode or self.partition_config is None:
            return set()
        model_type = self._get_model_type()
        embedding_ids = set()
        for name, module in self.module.named_modules():
            if not isinstance(module, nn.Linear) or not self._is_lm_head_name(name):
                continue
            if self._is_vocab_parallel_lm_head(module, name):
                continue
            spec = self.partition_config.find_matching_spec(name + ".weight", model_type)
            if spec is None or spec.partition_type != PartitionType.ROW:
                continue
            for partner in self._tied_weight_partners.get(id(module), []):
                if isinstance(partner, nn.Embedding):
                    embedding_ids.add(id(partner))
        return embedding_ids

    def _validate_row_parallel_head_ties(self, head):
        partners = self._tied_weight_partners.get(id(head), [])
        if any(not isinstance(partner, nn.Embedding) for partner in partners):
            raise NotImplementedError("Row-parallel output-head training can only share its weight with nn.Embedding "
                                      "modules, which are then sharded along the same hidden dimension.")
        for partner in partners:
            HiddenParallelEmbedding.validate_embedding(partner)
        # Validated partners were skipped by _slice_embedding, so they still alias the head's weight here.
        return self._find_tied_embedding_modules(head)

    def _replace_tied_row_parallel_embeddings(self, row_parallel_head, tied_embeddings):
        model_type = self._get_model_type()
        replacements = {}
        for embed_parent, embed_child_name, embed_module, embed_full_name in tied_embeddings:
            spec = self.partition_config.find_matching_spec(embed_full_name + ".weight", model_type)
            if spec is not None and spec.partition_type != PartitionType.ROW:
                log_dist(
                    f"AutoTP: the row-parallel output head '{row_parallel_head.name}' supersedes the configured "
                    f"'{spec.partition_type.value}' partitioning for tied embedding '{embed_full_name}'; it shares "
                    "the head's hidden-dimension shard instead.",
                    ranks=[0],
                    level=logging.WARNING)
            if embed_module not in replacements:
                hidden_parallel_embedding = HiddenParallelEmbedding(embed_module,
                                                                    self.mp_group,
                                                                    tied_row_parallel_linear=row_parallel_head,
                                                                    name=embed_full_name,
                                                                    tp_meta=self.tp_meta)
                # Guards re-entry when the replacement walk later reaches this module.
                setattr(hidden_parallel_embedding, "replaced", True)
                replacements[embed_module] = hidden_parallel_embedding
            setattr(embed_parent, embed_child_name, replacements[embed_module])
            log_dist(
                f"AutoTP: tied embedding '{embed_full_name}' shares the hidden-dimension shard of the "
                f"row-parallel output head '{row_parallel_head.name}'",
                ranks=[0])

    @staticmethod
    def _default_lm_head_patterns():
        return ("lm_head", "embed_out")

    def _lm_head_patterns(self):
        # AutoTPConfig.lm_head_patterns is the single source of truth once a partition_config
        # is supplied; the heuristic (no-config) path falls back to the legacy pair.
        if self.partition_config is not None and self.partition_config.lm_head_patterns:
            return tuple(self.partition_config.lm_head_patterns)
        return self._default_lm_head_patterns()

    def _is_lm_head_name(self, name):
        # Only the final path segment may match, so auxiliary projections whose names
        # merely contain "lm_head" (e.g. "lm_head_proj") are never captured.
        return str(name).split('.')[-1] in self._lm_head_patterns()

    def _is_vocab_parallel_lm_head(self, child, name):
        # VocabParallelLinear assumes an [vocab, hidden] nn.Linear weight; a Conv1D head
        # stores [hidden, vocab] and would be cut on the wrong dimension.
        return self.vocab_parallel_lm_head and isinstance(child, nn.Linear) and self._is_lm_head_name(name)

    def _create_vocab_parallel_layer(self, child, name):
        # A tied embedding gets the same gathered parameter, so it is still found as tied below.
        self._gather_zero3_params(child)
        tied_embeddings = self._validate_vocab_parallel_layer(child, name)
        setattr(child, "replaced", True)
        vocab_parallel_linear = VocabParallelLinear(child, self.mp_group, name=name, tp_meta=self.tp_meta)
        # Guards re-entry if this instance is later revisited by the same replacement walk,
        # e.g. when it is a sibling of the tied embedding and gets read again through
        # named_children() after that embedding's own swap already mutated the parent module.
        setattr(vocab_parallel_linear, "replaced", True)

        message = f"AutoTP: vocab_parallel_lm_head keeps '{name}'"
        replacements = {}
        for embed_parent, embed_child_name, embed_module, embed_full_name in tied_embeddings:
            self._warn_overridden_embedding_spec(embed_full_name)
            if embed_module not in replacements:
                setattr(embed_module, "replaced", True)
                vocab_parallel_embedding = VocabParallelEmbedding(embed_module,
                                                                  self.mp_group,
                                                                  tied_vocab_parallel_linear=vocab_parallel_linear,
                                                                  name=embed_full_name,
                                                                  tp_meta=self.tp_meta)
                setattr(vocab_parallel_embedding, "replaced", True)
                replacements[embed_module] = vocab_parallel_embedding
            setattr(embed_parent, embed_child_name, replacements[embed_module])
            message += f" and its tied embedding '{embed_full_name}'"
        log_dist(f"{message} vocabulary-sharded and installs the distributed causal-LM loss", ranks=[0])
        return vocab_parallel_linear

    def _find_tied_embedding_modules(self, lm_head):
        """Locate every registered embedding reference sharing lm_head's weight Parameter.

        Safe to call at any point during replacement: _slice_embedding refuses to touch a
        module recorded in _tied_vocab_parallel_embedding_ids (computed from the original,
        pre-replacement model in __init__), so a tied embedding's weight identity here is
        exactly what it was when that set was built, regardless of traversal order.
        """
        tied_embeddings = []
        for parent_name, parent in self.module.named_modules():
            # named_children() removes duplicate modules, hiding aliases on the same parent.
            for child_name, child in parent._modules.items():
                if isinstance(child, nn.Embedding) and getattr(child, "weight", None) is lm_head.weight:
                    full_name = f"{parent_name}.{child_name}" if parent_name else child_name
                    tied_embeddings.append((parent, child_name, child, full_name))
        return tied_embeddings

    def _validate_vocab_parallel_layer(self, child, name):
        tied_embeddings = self._find_tied_embedding_modules(child)
        for _, _, embedding, _ in tied_embeddings:
            VocabParallelEmbedding.validate_embedding(embedding)
        vocab_size = TensorParallel_Layer._shape_before_zero3_partition(child.weight)[0]
        partition_sizes = get_shard_size_list(vocab_size, self.mp_size, self.tp_meta, name)
        if min(partition_sizes) == 0:
            raise ValueError(f"vocab_parallel_lm_head requires nonempty vocabulary shards for tp_size={self.mp_size}, "
                             f"but '{name}' has {vocab_size} rows with tp_grain_size={self.tp_meta.tp_grain_size}")
        return tied_embeddings

    def _warn_overridden_lm_head_spec(self, name):
        # A no-gather vocab-parallel head ignores whatever the plan asked for, so say so rather
        # than letting an explicit lm_head spec disappear without a trace.
        param_name = name if name.endswith(".weight") else name + ".weight"
        spec = self.partition_config.find_matching_spec(param_name, self._get_model_type())
        if spec is None:
            return
        log_dist(
            f"AutoTP: vocab_parallel_lm_head supersedes the configured '{spec.partition_type.value}' "
            f"partitioning for '{name}'; the head stays vocabulary-sharded and its output is not gathered.",
            ranks=[0],
            level=logging.WARNING)

    def _warn_overridden_embedding_spec(self, name):
        # A tied vocab-parallel head forces its embedding to share the same vocab-dimension
        # shard, so any explicit spec configured for the embedding itself is ignored; say so
        # for the same reason _warn_overridden_lm_head_spec does for the head's own spec.
        if self.partition_config is None:
            return
        param_name = name if name.endswith(".weight") else name + ".weight"
        spec = self.partition_config.find_matching_spec(param_name, self._get_model_type())
        if spec is None:
            return
        log_dist(
            f"AutoTP: vocab_parallel_lm_head supersedes the configured '{spec.partition_type.value}' "
            f"partitioning for tied embedding '{name}'; it shares the vocabulary-parallel shard of its "
            "tied lm_head instead.",
            ranks=[0],
            level=logging.WARNING)

    def _resolve_vocab_parallel_lm_head(self):
        if self._vocab_parallel_lm_head_candidate is not None:
            return self._vocab_parallel_lm_head_candidate

        candidates = []
        for parent_name, parent in self.module.named_modules():
            for child_name, child in parent.named_children():
                full_name = f"{parent_name}.{child_name}" if parent_name else child_name
                if self._is_vocab_parallel_lm_head(child, full_name):
                    candidates.append((parent, child_name, child, full_name))

        if not candidates:
            raise ValueError("vocab_parallel_lm_head requires a supported nn.Linear named 'lm_head' or 'embed_out'")
        if len(candidates) > 1:
            names = [full_name for _, _, _, full_name in candidates]
            raise ValueError(f"Unable to choose among multiple vocab-parallel LM heads: {names}")

        _, _, child, full_name = candidates[0]
        self._validate_vocab_parallel_layer(child, full_name)
        self._vocab_parallel_lm_head_candidate = candidates[0]
        return self._vocab_parallel_lm_head_candidate

    def _replace_vocab_parallel_lm_head(self):
        parent, child_name, child, full_name = self._resolve_vocab_parallel_lm_head()
        if getattr(parent, child_name) is not child:
            raise RuntimeError(f"Vocab-parallel LM head '{full_name}' changed during AutoTP partitioning")
        setattr(parent, child_name, self._create_vocab_parallel_layer(child, full_name))

    def _replace_untied_input_embedding(self):
        """Shard the input embedding along the vocabulary (``tensor_parallel.vocab_parallel_embedding``).

        Returns the replaced module's name, or None when the embedding is tied to an output head that
        AutoTP already sharded, which leaves the embedding sharded with that head.
        """
        get_input_embeddings = getattr(self.module, "get_input_embeddings", None)
        embedding = get_input_embeddings() if callable(get_input_embeddings) else None
        if isinstance(embedding, TensorParallel_Layer):
            # A VocabParallelEmbedding or HiddenParallelEmbedding sharing its tied head's shard;
            # sharding it again would break the tie.
            return None
        if not isinstance(embedding, nn.Embedding):
            raise ValueError(
                "vocab_parallel_embedding needs a model whose get_input_embeddings() returns nn.Embedding, "
                f"got {type(embedding).__name__}")
        name = next(name for name, module in self.module.named_modules() if module is embedding)
        if hasattr(embedding.weight, DS_AUTOTP_UC_META):
            # _slice_embedding has already split it along the hidden dimension for a matching spec.
            raise ValueError(
                f"vocab_parallel_embedding: '{name}' is already partitioned by a matching tensor-parallel "
                "spec; remove that spec or make it 'skip' to shard the embedding along the vocabulary")
        for other_name, module in self.module.named_modules():
            if module is not embedding and getattr(module, "weight", None) is embedding.weight:
                raise NotImplementedError(f"vocab_parallel_embedding: the embedding weight is shared with "
                                          f"{other_name!r}; a tied embedding is sharded with its output head "
                                          "instead (vocab_parallel_lm_head or a row-parallel head)")
        self._gather_zero3_params(embedding)
        # The vocabulary is not made of attention heads, so it is split evenly like the vocabulary-parallel
        # output head. A split by key-value head count leaves ranks beyond that count with no rows.
        vocab_meta = dataclasses.replace(self.tp_meta, num_kv_heads=None)
        # A rank with no rows would fail its lookup while the other ranks wait in the all-reduce.
        vocab_size = TensorParallel_Layer._shape_before_zero3_partition(embedding.weight)[0]
        if min(get_shard_size_list(vocab_size, self.mp_size, vocab_meta, name)) == 0:
            raise ValueError(
                f"vocab_parallel_embedding requires nonempty vocabulary shards for tp_size={self.mp_size}, "
                f"but '{name}' has {vocab_size} rows with tp_grain_size={vocab_meta.tp_grain_size}")
        sharded = VocabParallelEmbedding(embedding, self.mp_group, name=name, tp_meta=vocab_meta)
        setattr(sharded, "replaced", True)
        # named_modules() lists a module once, but a model may register it under several names (T5's
        # set_input_embeddings() gives the encoder and decoder the same module). A name left on the old
        # module would look up its one shard as if it were the whole table.
        owners = []
        for parent in self.module.modules():
            for child_name, child in parent._modules.items():
                if child is embedding:
                    owners.append((parent, child_name))
        for parent, child_name in owners:
            setattr(parent, child_name, sharded)
        return name

    def _configure_gathered_column_tie_fallbacks(self):
        """Configure a replicated fallback for gathered output layers tied to embeddings."""
        if self._gathered_column_tie_fallbacks_configured:
            return
        if self.partition_config is None and not self.training_mode:
            self._gathered_column_tie_fallbacks_configured = True
            return

        named_modules = list(self.module.named_modules(remove_duplicate=False))
        embeddings = [(name, module) for name, module in named_modules
                      if isinstance(module, nn.Embedding) and hasattr(module, "weight")]
        get_input_embeddings = getattr(self.module, "get_input_embeddings", None)
        if callable(get_input_embeddings):
            input_embedding = get_input_embeddings()
            if input_embedding is not None and hasattr(input_embedding, "weight"):
                input_embedding_name = next(
                    (name for name, module in named_modules if module is input_embedding),
                    None,
                )
                is_known_embedding = any(module is input_embedding for _, module in embeddings)
                if input_embedding_name is not None and not is_known_embedding:
                    embeddings.append((input_embedding_name, input_embedding))
        if not embeddings:
            self._gathered_column_tie_fallbacks_configured = True
            return

        model_type = self._get_model_type()
        for module_name, module in named_modules:
            if not module_name or isinstance(module, nn.Embedding) or not hasattr(module, "weight"):
                continue
            if self._is_vocab_parallel_lm_head(module, module_name):
                continue

            tied_embedding_names = [
                embedding_name for embedding_name, embedding in embeddings if module.weight is embedding.weight
            ]
            if not tied_embedding_names:
                continue

            if self.partition_config is None:
                uses_gathered_column = self._is_lm_head_name(module_name) and module_name in self.all_reduce_linears
            else:
                spec = self.partition_config.find_matching_spec(module_name + ".weight", model_type)
                uses_gathered_column = (spec is not None and spec.partition_type == PartitionType.COLUMN
                                        and spec.gather_output)
            if not uses_gathered_column:
                continue

            self._tied_gathered_column_module_names.update((module_name, *tied_embedding_names))
            log_dist(
                f"AutoTP: '{module_name}.weight' is tied to embeddings {tied_embedding_names}; leaving these modules "
                "replicated to preserve tied weights with gathered output.",
                ranks=[0],
                level=logging.WARNING,
            )

        self._gathered_column_tie_fallbacks_configured = True

    def _get_model_type(self) -> Optional[str]:
        """Extract model type from module config or class name."""
        config = getattr(self.module, "config", None)
        if config is not None:
            model_type = getattr(config, "model_type", None)
            if model_type:
                return str(model_type).lower()
        module_str = str(type(self.module))
        # Try to extract model type from class name (e.g., "LlamaDecoderLayer" -> "llama")
        patterns = [
            r"(\w+)DecoderLayer",
            r"(\w+)Block",
            r"(\w+)Layer",
        ]
        for pattern in patterns:
            match = re.search(pattern, module_str)
            if match:
                return match.group(1).lower()
        return None

    def _slice_embedding(self, child, name, conv_linear_layer):
        if getattr(child, "replaced", False) == True:
            return
        if id(child) in self._tied_row_parallel_embedding_ids:
            # Replaced by _create_row_parallel_layer's HiddenParallelEmbedding, which shares the
            # tied head's shard; slicing a separate copy here would break the tie.
            return
        if self.vocab_parallel_lm_head and id(child) in self._tied_vocab_parallel_embedding_ids:
            # This embedding is tied to a vocab_parallel_lm_head and gets replaced by
            # _create_vocab_parallel_layer's VocabParallelEmbedding instead, sharing that
            # layer's vocab-dimension shard. Splitting it here on the hidden dimension as well
            # would leave the module double-partitioned and break the tied weight identity.
            return

        source = child.weight
        self._gather_zero3_params(child)
        mp_replace = ReplaceWithTensorSlicing(mp_group=self.mp_group)

        original_shape = tuple(child.weight.shape)
        partition_sizes = get_shard_size_list(original_shape[1], self.mp_size, self.tp_meta, name)
        if hasattr(child.weight, 'ds_tensor'):
            data = child.weight.ds_tensor.data.split(partition_sizes, dim=1)
        else:
            data = child.weight.data.split(partition_sizes, dim=1)
        data = data[mp_replace.gpu_index].to(get_accelerator().current_device_name())
        data = torch.nn.parameter.Parameter(data, requires_grad=False)

        new_embedding = nn.Embedding(child.weight.shape[0], data.shape[1])
        new_embedding.weight.data.copy_(data)
        setattr(
            new_embedding.weight, DS_AUTOTP_UC_META,
            _build_param_uc_restore_meta(partition_type='row',
                                         partition_dim=1,
                                         logical_shape=original_shape,
                                         output_shape=original_shape,
                                         partition_sizes=partition_sizes,
                                         target_partition_shape=tuple(new_embedding.weight.shape),
                                         original_shape=original_shape))
        # The sliced embedding owns a new parameter, so a caller's optimizer must be re-pointed to it.
        self.replacement_sources.sources.pop(id(child.weight), None)
        self.replacement_sources.sources[id(new_embedding.weight)] = [source]
        self.replacement_sources.discarded.add(id(source))
        setattr(child, "replaced", True)
        return new_embedding

    def register_replicated_grad_hooks(self, model):
        """Sum the gradients of replicated parameters marked grad_allreduce across the TP group.

        A parameter left replicated but applied to sharded activations (Qwen3's q_norm/k_norm
        normalize the local attention heads) receives a different partial gradient on every
        tensor-parallel rank. Without this reduction the ranks silently drift apart after the
        first optimizer step. Without a partition_config the heuristic path splits attention by
        heads, so the same holds for per-head q/k norms such as Persimmon's q_layernorm. The hook
        runs when the gradient is computed, before accumulation,
        so it holds under gradient accumulation and under the DeepCompile pass, whose compiled
        backward still accumulates leaf gradients through the autograd engine.

        Returns the ``(name, param)`` pairs skipped because they were frozen, so the engine can
        reject them if they are unfrozen later and would train without the reduction.
        """
        if self.mp_group is None or self.mp_size <= 1:
            return []

        def make_grad_allreduce_hook(group):

            def hook(grad):
                grad = grad.contiguous()
                dist.all_reduce(grad, group=group)
                return grad

            return hook

        model_type = self._get_model_type()
        registered = []
        frozen = []
        for param_name, param in model.named_parameters():
            if self.partition_config is None:
                # The heuristic path splits attention by heads, so a per-head q/k norm sees only this rank's heads.
                if not _PER_HEAD_QK_NORM.search(param_name):
                    continue
            else:
                spec = self.partition_config.find_matching_spec(param_name, model_type)
                if spec is None or not spec.grad_allreduce:
                    continue
            # vocab_parallel_embedding and vocab_parallel_lm_head shard their weight even when a skip spec names it.
            # The ranks then hold different rows, so summing their gradients would mix those rows.
            if getattr(param, DS_TENSOR_MODEL_PARALLEL, False):
                continue
            # A frozen parameter, such as one of a distillation teacher, has no gradient to reduce,
            # and PyTorch refuses hooks on tensors that do not require gradients.
            if not param.requires_grad:
                frozen.append((param_name, param))
                continue
            if getattr(param, "_ds_grad_allreduce_registered", False):
                continue
            param.register_hook(make_grad_allreduce_hook(self.mp_group))
            param._ds_grad_allreduce_registered = True
            registered.append(param_name)
        if registered:
            print_dist(
                f"AutoTP: registered tensor-parallel grad all-reduce for {len(registered)} replicated "
                f"parameters, e.g. {registered[0]!r}",
                ranks=[0])
        return frozen

    def update_mp_params(self, child, name=None):
        if getattr(child, "replaced", False) == True:
            return
        if not any(hasattr(param, DS_AUTOTP_UC_META) for param in child.parameters()):
            setattr(child, "replaced", True)
            return
        tp_index = dist.get_rank(group=self.mp_group) if self.mp_group is not None else 0
        # AutoTP does not shard high-dimensional weights, so their dimension attributes must stay whole.
        # Some wrappers, such as Qwen2-VL PatchEmbed, keep that weight in a direct child module.
        has_unsharded_high_dimensional_param = any(param.dim() >= 3 for param in child.parameters(recurse=False))
        if not has_unsharded_high_dimensional_param:
            has_unsharded_high_dimensional_param = any(param.dim() >= 3 for module in child.children()
                                                       for param in module.parameters(recurse=False))
        if has_unsharded_high_dimensional_param:
            setattr(child, "replaced", True)
            return
        # Replicated-K/V attention follows query heads; K/V aliases stay whole and the
        # group count follows the local query shard.
        replicated_kv_attention = is_replicated_kv_attention(child, getattr(self, "_replicates_kv_block", False))
        param_list = list(_MP_PARAM_ATTRS)
        for param in param_list:
            if "Yuan" in str(child) and 'embed_dim' in param_list:
                param_list.remove('embed_dim')
            if hasattr(child, param):
                if replicated_kv_attention and param in _SHARDED_KV_HEAD_ATTRS:
                    continue
                param_val = getattr(child, param)
                # get_shard_size selects its partitioning strategy from the module name, so the
                # attributes must be sharded under the same name as the weights they describe.
                setattr(child, param, get_shard_size(param_val, self.mp_size, self.tp_meta, name, rank=tp_index))
        # Recompute groups from the local query shard. The module may expose the K/V head count
        # under any of the runtime aliases in _MODULE_KV_HEAD_ATTRS.
        num_heads = getattr(child, "num_heads", None)
        if replicated_kv_attention and hasattr(child, "num_key_value_groups") and num_heads is not None:
            child.num_key_value_groups = replicated_kv_group_count(child, num_heads)
        setattr(child, "replaced", True)

    def update_linear_policies(self):
        self.conv_linear_layer = False
        if self.linear_layer_setting is not None:
            self.linear_policies = {self.linear_layer_setting[0]: self._replace}
            if len(self.linear_layer_setting) == 2:
                self.linear_policies.update({self.linear_layer_setting[1]: self._slice_embedding})
        else:
            import transformers
            if self.orig_layer_impl is transformers.models.gpt2.modeling_gpt2.GPT2Block:
                try:
                    self.conv_linear_layer = True
                    self.linear_policies = {transformers.pytorch_utils.Conv1D: self._replace}
                except ImportError:
                    self.linear_policies = {nn.Linear: self._replace}
            else:
                self.linear_policies = {nn.Linear: self._replace, nn.Embedding: self._slice_embedding}

    def _replace_autoep_shared_experts(self, autoep_layer, autoep_name):
        for child_name in ("shared_experts", "shared_experts_gate"):
            child = getattr(autoep_layer, child_name, None)
            if child is None:
                continue
            full_name = f"{autoep_name}.{child_name}" if autoep_name else child_name
            if self.partition_config is not None and hasattr(child, "weight") and _weight_ndim(child.weight) == 2:
                new_child = self._replace_with_config(child, full_name)
                if new_child is not None:
                    setattr(autoep_layer, child_name, new_child)
            elif child.__class__ in self.linear_policies:
                setattr(autoep_layer, child_name, self.linear_policies[child.__class__](child, full_name,
                                                                                        self.conv_linear_layer))
            elif any(isinstance(child, lp) for lp in self.linear_policies):
                key = next(lp for lp in self.linear_policies if isinstance(child, lp))
                setattr(autoep_layer, child_name, self.linear_policies[key](child, full_name, self.conv_linear_layer))
            else:
                self._replace_module(child, full_name, "")
                self.update_mp_params(child, full_name)

    def _replace_module(self, r_module, prev_name='', prev_class_name=''):
        if prev_name == '' and prev_class_name == '':
            self._configure_gathered_column_tie_fallbacks()

        for name, child in r_module.named_children():
            if getattr(child, "ds_autotp_parsed", False):
                continue
            if isinstance(child, TensorParallel_Layer):
                # A TP1 layer with mp_group=None (e.g., LinearLayer.from_weights) is not
                # sharded; only skip layers that carry their own partition groups.
                if child.mp_group is not None and child.tp_world_size > 1:
                    continue
            if getattr(child, "_is_autoep_layer", False):
                full_name = prev_name + '.' + name if prev_name else name
                self._replace_autoep_shared_experts(child, full_name)
                continue

            if prev_class_name == "":
                class_name = prev_name
            elif prev_name == "":
                class_name = prev_class_name
            else:
                class_name = prev_class_name + '.' + prev_name
            checking_key = self.prefix + '.' + class_name + '.' + name + '.' if class_name != "" else self.prefix + '.' + name + '.'
            if Loading.is_load_module(child) and self.state_dict is not None:
                if any(checking_key in item for item in self.state_dict):
                    Loading.load(child, self.state_dict, checking_key, self.mp_group)
                else:
                    continue
            elif self.state_dict is not None:
                Loading.load_unlisted_affine_leaf(child, self.state_dict, checking_key)
            if len(child._buffers) != 0 and self.state_dict is not None:
                Loading.load_buffer(child, self.state_dict, checking_key)

            # When using partition_config (custom patterns/presets), use pattern-based routing
            # instead of linear_policies. This keeps all pattern logic centralized here.
            if self.partition_config is not None:
                full_name = class_name + '.' + name if class_name else name
                if full_name in self._tied_gathered_column_module_names:
                    continue
                elif isinstance(child, nn.Embedding):
                    # Check if embedding matches any pattern
                    param_name = full_name + ".weight"
                    model_type = self._get_model_type()
                    spec = self.partition_config.find_matching_spec(param_name, model_type)
                    if spec is not None and spec.partition_type != PartitionType.SKIP:
                        new_child = self._slice_embedding(child, full_name, False)
                        if new_child is not None:
                            setattr(r_module, name, new_child)
                    # If no pattern matched or skip, leave embedding unchanged
                elif hasattr(child, "weight") and _weight_ndim(child.weight) == 2:
                    new_child = self._replace_with_config(child, full_name)
                    if new_child is not None:
                        setattr(r_module, name, new_child)
                else:
                    self._replace_module(child, name, class_name)
                    self.update_mp_params(child, full_name)
            # Traditional path: use linear_policies for type-based routing
            elif child.__class__ in self.linear_policies:
                setattr(r_module, name, self.linear_policies[child.__class__](child, prev_name + '.' + name,
                                                                              self.conv_linear_layer))
            elif any(isinstance(child, lp) for lp in self.linear_policies):
                # Added for falcon model support
                # Note: isinstance will account for class inheritance, child.__class__ does not
                key = None
                for lp in self.linear_policies:
                    if isinstance(child, lp):
                        key = lp
                        break
                assert key is not None
                setattr(r_module, name, self.linear_policies[key](child, prev_name + '.' + name,
                                                                  self.conv_linear_layer))
            else:
                self._replace_module(child, name, class_name)
                # Descendants have now been replaced and carry universal-checkpoint TP metadata.
                # Keep logical dimensions whole when no parameter in this subtree was actually sharded.
                self.update_mp_params(child, name)
        return r_module

    def _replace_last_linear_module(self, r_module):
        self._configure_gathered_column_tie_fallbacks()
        name = next((pattern for pattern in self._lm_head_patterns() if hasattr(r_module, pattern)), None)
        if name is None:
            return r_module
        child = getattr(r_module, name)
        if name in self._tied_gathered_column_module_names:
            return r_module
        if child.__class__ in self.linear_policies:
            setattr(r_module, name, self.linear_policies[child.__class__](child, name, self.conv_linear_layer))
        return r_module
