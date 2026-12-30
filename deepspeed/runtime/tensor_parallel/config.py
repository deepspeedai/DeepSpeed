# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from enum import Enum
from deepspeed.runtime.config_utils import DeepSpeedConfigModel
import torch
from pydantic import Field
from typing import Optional, Dict, Any, Literal


class AUTOTP_MODE(Enum):
    TRAINING = "TRAINING"
    INFERENCE = "INFERENCE"


class TPConfig(DeepSpeedConfigModel):
    """ Configure tensor parallelism settings """

    tp_size: int = 1
    """ Number of devices to split the model across using tensor parallelism. """

    tp_grain_size: int = 1
    "The variable required by the autoTP parser has not been activated in training yet"
    "as it depends on the gather logic that supports uneven partitioning. "
    "Desired MLP/lm_head tp size granularity. DNN library favors tensor size in granularity of power of 2, we pick 64 as a default size."

    mpu: object = None
    """
    A model parallelism unit object that implements
    ``get_{model,data}_parallel_{rank,group,world_size}()``.
    """

    tp_group: object = None


class TPTrainingConfig(DeepSpeedConfigModel):

    dtype: torch.dtype = torch.float16
    """
    Desired model data type, will convert model to this type.
    """

    autotp_size: int = 0
    """
    In automatic tensor-parallelism training, 'tensor_parallel_size'
    When set to 0, indicates that it is disabled.
    """
    tp_overlap_comm: bool = False
    """ Whether to overlap communication with computation. Currently, only allreduce supports overlap. """

    sequence_sharding: bool = False
    """
    Split the hidden states between the tensor-parallel blocks (attention, MLP) along the sequence over the
    tensor-parallel ranks, so norms and residual adds run on 1/tp of the tokens (what Megatron-LM calls sequence
    parallelism; unrelated to Ulysses ``sequence_parallel_size``). The row-parallel all-reduce becomes a
    reduce-scatter and each block input is all-gathered. Decoder models built from attention and MLP blocks only.
    """

    sequence_sharding_overlap: bool = True
    """
    With sequence_sharding: run the column-parallel linears that read a block input (q/k/v, gate/up) in one
    autograd node and overlap the reduce-scatter of their input gradient with their weight-gradient GEMMs. Not used
    for ZeRO-3 partitioned weights.
    """

    vocab_parallel_lm_head: Optional[bool] = None
    """True requires vocabulary sharding, False disables it, and None follows a supported HF tied-embedding plan."""

    vocab_parallel_ce_backend: Literal["torch", "liger", "fused_linear"] = "torch"
    """Optional Liger CE acceleration, or ``fused_linear`` to fuse the LM-head projection into the loss;
    the PyTorch reference remains the default."""

    vocab_parallel_embedding: bool = False
    """
    Shard an input embedding that is not tied to the output layer along the vocabulary: each rank keeps 1/tp of the
    rows, looks up the tokens in its part and the partial results are summed over the tensor-parallel group. A tied
    embedding is sharded with its output head instead (vocab_parallel_lm_head or a row-parallel head), and raises an
    error when that head stays replicated.
    """

    tensor_parallel: TPConfig = Field({}, alias="tp")
    """
    Configuration for tensor parallelism used to split the model across several
    GPUs. Expects a dictionary containing values for :any:`DeepSpeedTPConfig`.
    """

    injection_policy_tuple: Optional[tuple] = None

    # New configurable AutoTP settings
    partition_config: Optional[Dict[str, Any]] = None
    """
    Configuration for the new configurable AutoTP API.
    Allows users to specify custom layer partitioning rules via TPLayerSpec.

    Example:
        "partition_config": {
            "use_default_specs": false,
            "layer_specs": [
                {
                    "patterns": [".*\\.o_proj\\.weight$", ".*\\.down_proj\\.weight$"],
                    "partition_type": "row"
                },
                {
                    "patterns": [".*\\.[qkv]_proj\\.weight$"],
                    "partition_type": "column"
                },
                {
                    "patterns": [".*\\.gate_up_proj\\.weight$"],
                    "partition_type": "column",
                    "shape": [2, -1],
                    "partition_dim": 0
                }
            ]
        }
    """

    preset_model: Optional[str] = None
    """
    Use a built-in preset for common model architectures.
    Available presets: "llama", "bloom", "chatglm", "mixtral", "deepseek_v2", "qwen2", "phi3"
    """

    #The following parameters are required by autoTP parser.
    ########################################
    keep_module_on_host: bool = False
    """
    When loading checkpoints to model parameters, they are moved to the device. In very large models
    this might fill the device and cause OOM. Setting this flag to true, will keep checkpoints on
    host and not move them directly to the device (giving an option to quantize checkpoint data before
    moving it to the device for example).
    """

    replace_with_kernel_inject: bool = Field(False, alias="kernel_inject")
    """
    Set to true to inject inference kernels for models such as, Bert, GPT2,
    GPT-Neo and GPT-J.  Otherwise, the injection_dict provides the names of two
    linear layers as a tuple:
    `(attention_output projection, transformer output projection)`
    """

    ########################################

    def get_partition_config_object(self):
        """
        Get the AutoTPConfig object from the configuration.
        Returns None if no custom config is specified.
        """
        from deepspeed.module_inject.autotp_config import AutoTPConfig, AutoTPPresets, merge_autotp_configs

        config = None

        # First check for preset
        if self.preset_model:
            config = AutoTPPresets.get_preset(self.preset_model)

        # Then check for custom config
        if self.partition_config:
            custom_config = AutoTPConfig.from_dict(self.partition_config)
            if config and custom_config.use_default_specs:
                config = merge_autotp_configs(config, custom_config)
            else:
                config = custom_config

        if config:
            config.tp_size = self.autotp_size

        return config


def get_tensor_parallel_config(ds_config):

    if 'tensor_parallel' in ds_config:
        return TPTrainingConfig(**ds_config['tensor_parallel'])
    return TPTrainingConfig()


def _get_hf_tp_plan(model):
    """Extract tp_plan from HuggingFace model.

    Merge plans from the model config, model class, and runtime instance.
    HuggingFace may replace the instance plan with an expanded base-model plan,
    while model-level entries such as lm_head remain only on the model class.
    """
    config = getattr(model, 'config', None)
    base_plan = getattr(config, 'base_model_tp_plan', None) if config else None
    class_plan = getattr(type(model), '_tp_plan', None)
    instance_dict = getattr(model, '__dict__', {})
    runtime_plan = instance_dict.get('_tp_plan')

    merged_plan = {}
    canonical_patterns = set()
    for plan in (base_plan, class_plan, runtime_plan):
        if not isinstance(plan, dict):
            continue
        for pattern, style in plan.items():
            canonical_pattern = pattern[len('model.'):] if pattern.startswith('model.') else pattern
            if pattern.startswith('model.') and canonical_pattern in canonical_patterns:
                continue
            merged_plan[pattern] = style
            canonical_patterns.add(canonical_pattern)

    if merged_plan:
        from deepspeed.module_inject.tp_plan_converter import TPPlanConverter
        TPPlanConverter.supplement_replicated_qk_norm(merged_plan, model)

    return merged_plan or None
