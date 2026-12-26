# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Various symbolic constants used for model checkpointing
"""

#########################################
# Optimizer checkpoint keys
#########################################
OPTIMIZER_STATE_DICT = "optimizer_state_dict"
FP32_GROUPS = "fp32_groups"
FP32_FLAT_GROUPS = 'fp32_flat_groups'

BASE_OPTIMIZER_STATE = 'base_optimizer_state'
BASE_OPTIMIZER_STATE_STEP = 'base_optimizer_state_step'
SINGLE_PARTITION_OF_FP32_GROUPS = "single_partition_of_fp32_groups"
PARAM_GROUPS = 'param_groups'
GROUP_PADDINGS = 'group_paddings'
PARAM_ALIGNMENT_PADDINGS = 'param_alignment_paddings'
PARTITION_COUNT = 'partition_count'
ZERO_STAGE = 'zero_stage'
ZERO3_SUB_GROUP_PARAMS = 'zero3_sub_group_params'
PARAM_GROUP_PARAM_NAMES = 'param_group_param_names'
CLIP_GRAD = 'clip_grad'
FP32_WEIGHT_KEY = "fp32"
LOSS_SCALER = 'loss_scaler'

#########################################
# Module checkpoint keys
#########################################
PARAM = 'param'
PARAM_SHAPES = 'param_shapes'
BUFFER_NAMES = 'buffer_names'
FROZEN_PARAM_SHAPES = 'frozen_param_shapes'
FROZEN_PARAM_FRAGMENTS = 'frozen_param_fragments'

#########################################
# Checkpoint naming constants
#########################################
MODEL_FILE_PREFIX = 'mp_rank_'
ZERO_FILE_PREFIX = 'zero_pp_rank_'
OPTIM_FILE_SUFFIX = '_optim_states.pt'
MODEL_FILE_SUFFIX = '_model_states.pt'
LAYER_FILE_PREFIX = 'layer_'
BF16_ZERO_FILE_PREFIX = 'bf16_' + ZERO_FILE_PREFIX
FP16_ZERO_FILE_PREFIX = 'fp16_' + ZERO_FILE_PREFIX
CHECKPOINT_PARALLEL_DIMS = 'checkpoint_parallel_dimensions'
CHECKPOINT_PP_DEGREE = 'pp_degree'
CHECKPOINT_TP_DEGREE = 'tp_degree'

#########################################
# Checkpoint utility keys
#########################################
DS_VERSION = 'ds_version'

#########################################
# Universal Checkpoint keys
#########################################
UNIVERSAL_CHECKPOINT_INFO = 'universal_checkpoint_info'
UNIVERSAL_CHECKPOINT_VERSION_KEY = 'universal_checkpoint_version'
# Reserve version 0.1  for the hardcoded logic used in BLOOM-176B training
UNIVERSAL_CHECKPOINT_VERSION_VALUE = 0.5
# Attribute name used to store AutoTP universal-checkpoint metadata on torch Parameters.
DS_AUTOTP_UC_META = "ds_autotp_universal_checkpoint_meta"
AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS = "autotp_unsupported_parameter_patterns"
# Geometric description of how each parameter is sharded, keyed by parameter pattern.
# Written alongside the pattern lists below rather than replacing them, so a converter
# that predates it simply does not see the key. See checkpoint/affine_ir_spec.md.
AFFINE_MAP = 'affine_map'
AFFINE_MAP_VERSION = 'version'
AFFINE_MAP_PARAMS = 'params'

# Vocabulary padding
VOCAB_TENSOR = 'vocab_tensor'
PADDED_VOCAB_SIZE = 'padded_vocab_size'
ORIGINAL_VOCAB_SIZE = 'original_vocab_size'

# Parameter splitting/merging
PARAM_SLICE_MAPPINGS = 'param_slice_mappings'
# Set where the fragments are known to follow the flat buffer, also with round_robin_gradients.
SLICE_MAPPINGS_FOLLOW_FLAT_BUFFER = 'slice_mappings_follow_flat_buffer'
ROUND_ROBIN_FLAT_ORDER = 'round_robin_flat_order'
CAT_DIM = "cat_dim"
# Following is a special case where a parameter effectively contains sub parameters.
# As an example, consider Megatron-DeepSpeed GPT SWIGLU implementation (mlp.h_to_4h).
# In this case, a single parameter ia allocated contiguously, but used as separate parameters.
# When using universal checkpoint, we have to normalize the representation of the full parameter.
# We normalize it by concatenating all slices of the sub params and then concatenating the sub params.
# All concat operations are done on CAT_DIM (currently, no support for different concat dims sub params and TP slicing).
# Similarly, load_hp_checkpoint_state has to take the needed actions when loading from universal.
PARAM_N_SUB_PARAMS = "param_n_sub_params"

SUB_PARAM_SHAPE = "sub_param_shape"

# Regex list of parameters that require special handling
VOCABULARY_PARAMETER_PATTERNS = 'vocabulary_parameter_patterns'
PIPELINE_REPLICATED_PARAMETER_PATTERNS = 'pipeline_replicated_parameter_patterns'
PARAMETER_TO_AVERAGE_PATTERNS = 'parameter_to_average_patterns'
PARAMETER_WITH_ROW_PARALLELISM_PATTERNS = 'parameter_with_row_parallelism_patterns'
TP_REPLICATED_PARAMETER_PATTERNS = 'tp_replicated_parameter_patterns'
PARAMETER_WITH_2_SUB_PARAMS_CAT_DIM_0 = 'parameter_with_2_sub_params_cat_dim_0'
PARAMETER_WITH_SUB_PARAMS = 'parameter_with_sub_params'
# Per-rank width of every sub-parameter, keyed by the same pattern used in
# PARAMETER_WITH_SUB_PARAMS. Kept as a separate top-level key so that converters predating
# uneven sub-parameter support simply do not see it, instead of failing to build a
# SubparamShape from an unexpected field.
SUB_PARAM_SHARD_WIDTHS = 'sub_param_shard_widths'  # UCP version 0.4
SUB_PARAMS_SHAPE = 'sub_params_shape'

#########################################
# AutoEP Checkpoint keys
#########################################
AUTOEP_LAYERS_KEY = 'ds_autoep_layers'
AUTOEP_LAYERS_KEY_LEGACY = 'autoep_layers'
AUTOEP_EXPERT_KEY_PREFIX = 'expert_key_prefix'
AUTOEP_NUM_EXPERTS = 'num_experts'
AUTOEP_NUM_LOCAL_EXPERTS = 'num_local_experts'
AUTOEP_EP_SIZE = 'ep_size'
AUTOEP_EXPERT_PLACEMENT = 'expert_placement'
AUTOEP_AFFINE_MAPS = 'affine_maps'
DS_AUTOEP_UC_META = 'ds_autoep_uc_meta'
AUTOEP_PARAM_LOGICAL_SHAPE = 'logical_shape'
AUTOEP_PARAM_EP_RANK = 'ep_rank'
AUTOEP_PARAM_LOCAL_EXPERTS = 'local_experts'
AUTOEP_ZERO12_REQUIRED_FIELDS = (
    AUTOEP_EXPERT_KEY_PREFIX,
    AUTOEP_NUM_EXPERTS,
    AUTOEP_NUM_LOCAL_EXPERTS,
    AUTOEP_EP_SIZE,
)
AUTOEP_ZERO3_EXPERT_STATE_FORMAT_KEY = 'checkpoint_format'
AUTOEP_ZERO3_PARTITIONED_EXPERT_STATE_FORMAT = 'zero3_partitioned'
AUTOEP_ZERO3_EXPERT_STATE_FORMAT_VERSION_KEY = 'checkpoint_format_version'
AUTOEP_ZERO3_EXPERT_STATE_FORMAT_VERSION = 1
AUTOEP_PLACEMENT_VERSION_KEY = 'version'
AUTOEP_PLACEMENT_VERSION = 1
AUTOEP_PLACEMENT_NUM_EXPERTS = 'num_experts'
AUTOEP_PLACEMENT_EP_SIZE = 'ep_size'
AUTOEP_PLACEMENT_RANKS = 'ranks'
AUTOEP_PLACEMENT_RANK = 'rank'
AUTOEP_PLACEMENT_EXPERTS = 'experts'

#########################################
# Universal Checkpoint EP keys
#########################################
EP_IS_EXPERT_PARAM = 'is_expert_param'
EP_NUM_EXPERTS = 'ep_num_experts'
EXPERT_PARAMETER_PATTERNS = 'expert_parameter_patterns'

#########################################
# AutoEP + AutoTP folding metadata keys
#########################################
FOLDING_METADATA_KEY = 'folding'
FOLDING_METADATA_VERSION = 1
FOLDING_TP_SIZE = 'tp_size'
FOLDING_TP_RANK = 'tp_rank'
FOLDING_EP_SIZE = 'ep_size'
FOLDING_EP_RANK = 'ep_rank'
FOLDING_ETP_SIZE = 'etp_size'
FOLDING_ETP_RANK = 'etp_rank'
FOLDING_ZERO_PARTITION_GROUP = 'zero_partition_group'
FOLDING_ZERO_PARTITION_RANK = 'zero_partition_rank'
FOLDING_ZERO_PARTITION_COUNT = 'zero_partition_count'
FOLDING_DISPATCH_STRATEGY = 'dispatch_strategy'
FOLDING_SHARED_EXPERT_PLACEMENT = 'shared_expert_placement'
FOLDING_FAMILY = 'family'
FOLDING_PARAM_FAMILIES = 'param_families'
