---
title: "Automatic Tensor Parallelism (Training)"
tags: training tensor-parallelism
---

This tutorial covers **Automatic Tensor Parallelism** for combining tensor parallelism with ZeRO optimization during training. For inference-only tensor parallelism, see [Automatic Tensor Parallelism (Inference)](/tutorials/automatic-tensor-parallelism/).

## Contents
- [Introduction](#introduction)
- [Quick Start](#quick-start)
- [HuggingFace tp_plan Support](#huggingface-tp_plan-support)
- [Sequence Sharding](#sequence-sharding)
- [Vocabulary-parallel LM Loss](#vocabulary-parallel-lm-loss)
- [Custom Layer Specifications](#custom-layer-specifications)
- [Inspecting the parallel layout](#inspecting-the-parallel-layout)
- [Limitations](#limitations)

## Introduction

The AutoTP Training API enables hybrid parallelism by combining:
- **Tensor Parallelism (TP)**: Split model weights across GPUs within a node
- **Data Parallelism (DP)**: Replicate model across GPU groups
- **ZeRO Optimization**: Memory-efficient optimizer states (Stage 0, 1, or 2)

Tensor parallelism (TP) splits the computations and parameters of large layers
across multiple GPUs so each rank holds only a shard of the weight matrix. This
is an efficient way to train large-scale transformer models by reducing per-GPU
memory pressure while keeping the layer math distributed across the TP group.


## Quick Start

### Basic Usage

AutoTP training can be enabled entirely through the DeepSpeed config. When
`tensor_parallel` is set in the config, `deepspeed.initialize(...)` applies
AutoTP sharding during engine initialization, so the training loop itself does
not change.

```python
import torch
import deepspeed

# 1. Create your model
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B")

# 2. Define the DeepSpeed config with tensor_parallel settings
ds_config = {
    "train_micro_batch_size_per_gpu": 1,
    "zero_optimization": {"stage": 2},
    "bf16": {"enabled": True},
    "tensor_parallel": {"autotp_size": 4},
}

# 3. Initialize DeepSpeed with AutoTP + ZeRO
engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    optimizer=optimizer,
    config=ds_config,
    mpu=mpu  # Model parallel unit (optional if you provide tp_group elsewhere)
)

# 4. Train as usual
for batch in dataloader:
    outputs = engine(input_ids=batch["input_ids"], labels=batch["labels"])
    engine.backward(outputs.loss)
    engine.step()
```

Compatibility note: For backward compatibility, you can still call
`set_autotp_mode(training=True)` and `deepspeed.tp_model_init(...)`, but they
are not required when the DeepSpeed config provides the necessary
`tensor_parallel` settings.

### Preset-based Sharding

If your model matches a built-in preset, set `tensor_parallel.preset_model` in the DeepSpeed config:

```json
{
    "train_batch_size": 8,
    "train_micro_batch_size_per_gpu": 1,
    "bf16": { "enabled": true },
    "zero_optimization": { "stage": 2 },
    "tensor_parallel": {
        "autotp_size": 4,
        "preset_model": "llama"
    }
}
```

For the list of available presets, see [supported models](https://deepspeed.readthedocs.io/en/latest/training.html#autotp-supported-models).



## HuggingFace tp_plan Support

Many HuggingFace models (e.g. Llama, Qwen, Gemma2) ship with a built-in
`base_model_tp_plan` in their model config that describes how each layer
should be partitioned for tensor parallelism. DeepSpeed can automatically
detect and use this plan, so you do not need to configure `preset_model` or
`partition_config` for these models.

When `tensor_parallel` is set in the DeepSpeed config, the initialization
follows this priority:

1. **Custom `partition_config`** (highest): User-defined regex patterns.
2. **HuggingFace `tp_plan`**: Automatically extracted from
   `model._tp_plan` or `model.config.base_model_tp_plan`.
3. **AutoTP heuristics** (lowest): Built-in parser based on module structure.

For models that define a `tp_plan`, you only need a minimal config:

```json
{
    "train_micro_batch_size_per_gpu": 1,
    "zero_optimization": { "stage": 2 },
    "bf16": { "enabled": true },
    "tensor_parallel": { "autotp_size": 4 }
}
```

DeepSpeed will read the model's `tp_plan` at initialization and convert it to
internal partition rules. The supported types are `colwise`, `rowwise`,
and `colwise_gather_output`(`colwise_rep`). The gathered column styles shard
the linear weight along its output dimension and AllGather the local output
shards so every tensor-parallel rank receives the complete output. For untied
output layers, the output dimension does not need to be divisible by
`autotp_size`; DeepSpeed uses uneven local shards and gathers back to the
original logical output size.

Gathered column parallelism currently supports untied output layers. If an
output layer such as `lm_head` shares the same runtime `Parameter` object with
an embedding, DeepSpeed leaves both modules replicated and applies tensor
parallelism to the remaining matched layers. This preserves the tie without
silently cloning the weight, but does not reduce the embedding or output-layer
memory footprint. A coupled vocabulary-parallel embedding is required to shard
the tied weight and is not yet implemented. This fallback uses actual `Parameter`
identity rather than model configuration metadata such as `tie_word_embeddings`.

Additional HuggingFace types such as `local_colwise` and `local_rowwise` are
not yet handled and fall back to AutoTP preset-based partitioning.

For an `lm_head` or `embed_out`, an explicit `row` partition rule also
supports eager training with a replicated input. The head slices the input to
match its weight shard, reduces the complete output, and reconstructs the full
input gradient across tensor-parallel ranks. Bias stays replicated; uneven
hidden dimensions and both flattened and sequence-shaped inputs are supported.
The default training output-head layout remains column parallel. A head tied
to its input embedding (`tie_word_embeddings`) is also supported: DeepSpeed
shards every tied `nn.Embedding` along the same hidden dimension, so the pair
keeps reading from and accumulating gradients into a single per-rank weight
shard, and all-gathers each token's embedding slices into the full hidden
activation. A conflicting explicit spec on the tied embedding is superseded
with a warning. The embedding options `max_norm` and `sparse`, custom
embedding forwards other than Gemma3's scaled embedding, weights tied to
modules other than `nn.Embedding`, and reshaped/non-input-dimension shards are
rejected rather than silently breaking a parameter tie. Deferred DeepCompile
collectives are not supported for this output-head path. Note that a
row-parallel head all-reduces the complete vocabulary logits; for tied models,
`vocab_parallel_lm_head` avoids that and keeps logits sharded.

If you need to override the model's built-in `tp_plan`, provide a
`partition_config` in the DeepSpeed config -- it takes precedence.


## Sequence Sharding

By default every TP rank runs the norms, residual adds and other token-wise ops of a
decoder layer on the whole sequence and keeps their activations at full size, and
each column-parallel linear all-reduces its own input gradient in backward. With
`sequence_sharding`, the hidden states between the attention and MLP blocks are
split along the sequence over the TP ranks, 1/tp of the tokens each:

```json
"tensor_parallel": {
    "autotp_size": 4,
    "sequence_sharding": true
}
```

Each block all-gathers its input before its column-parallel linears, and its
row-parallel linear reduce-scatters its output instead of all-reducing it. In
backward, one reduce-scatter per block sums the input gradients of all its
column-parallel linears. The gradients of replicated parameters inside the decoder
layers (norm weights, row-parallel biases) are summed over the TP group, since each
rank now sees part of the sequence. This is the scheme Megatron-LM calls sequence
parallelism; it is unrelated to DeepSpeed's Ulysses sequence parallelism
(`sequence_parallel_size`), and the two are not combined.

`sequence_sharding_overlap` (default `true`) runs the column-parallel linears that
read a block input in one autograd node, saves only this rank's part of the input
for backward, and overlaps the backward reduce-scatter with the weight-gradient
GEMMs. ZeRO-3 partitioned weights use the plain path, and so do weights with
tensor hooks (such as the sum of GPTBigCode's shared key/value rows), whose hooks
PyTorch would skip under non-reentrant activation checkpointing. The TP ranks agree
on the path at the start of each forward pass that follows a backward, so a hook
registered on one rank only moves every rank to the plain path.

Requirements, checked at `deepspeed.initialize()`:

- Every tensor-parallel linear inside the decoder layers belongs to a block (the
  parent module of a row-parallel linear), the blocks are inside one numbered layer
  list (such as `model.layers`), and every decoder layer has at least one block.
- A block is neither a whole decoder layer nor inside another block: the
  row-parallel linears sit inside the attention and MLP modules, not directly in the
  decoder layer (as OPT's `fc2` does), because the decoder layer adds the residual to
  the block output.
- The sequence length is divisible by `autotp_size` (checked in the forward pass).
- `output_hidden_states` is not requested (checked in the forward pass): the
  decoder layers' outputs hold only this rank's part of the sequence.
- No column-parallel layer gathers its output, and the DeepCompile `autotp` pass is
  not used.
- No AutoEP MoE layer is inside the decoder layers: AutoEP + AutoTP folding expects
  every TP rank to hold the whole sequence.
- No other routed MoE layer (a module with `experts` and a `gate` or `router`) is
  inside the decoder layers: the TP ranks hold different tokens, so they could call
  different experts, and a gradient sum or block gather that runs on some ranks only
  would hang.

The modules of a decoder layer outside its blocks (an MLP left unsharded, for
example) run on this rank's part of the sequence, so they must act on each token
alone, and they must use every one of their parameters on every rank whatever the
tokens are: a replicated parameter's gradient is summed over the TP group, and a
rank whose tokens skip the parameter would not join that sum. Shard every attention
module: an unsharded attention would attend over the wrong tokens. These two
conditions are not checked.

At ZeRO stages 0, 1 and 2 the gradient sum of a replicated parameter runs in a
tensor hook. PyTorch 2.8 and 2.9 skip that hook when a custom autograd function,
such as a fused norm kernel, saves the parameter inside non-reentrant activation
checkpointing (the Hugging Face `gradient_checkpointing_enable()` default); the
backward pass then raises an error instead of training on a partial gradient.
PyTorch 2.13 and later run the hook.
ZeRO-3 sums these gradients after accumulation and is not affected.

The hidden states are gathered again after the last decoder layer, so the final
norm, output layer and loss see the whole sequence. Combine with
`vocab_parallel_lm_head` (below) to keep the output layer and loss sharded as well.

## Vocabulary-parallel LM Loss

Causal language models normally gather the complete `lm_head` output before
computing cross entropy. To keep an output vocabulary sharded, enable
`vocab_parallel_lm_head`:

```json
{
    "train_micro_batch_size_per_gpu": 1,
    "zero_optimization": { "stage": 2 },
    "tensor_parallel": {
        "autotp_size": 4,
        "vocab_parallel_lm_head": true
    }
}
```

DeepSpeed then keeps `lm_head` (or `embed_out`) local to each TP rank and
installs a pure-PyTorch distributed causal-LM loss through the model's
`loss_function` hook. The loss computes a numerically stable distributed
log-sum-exp and target lookup without gathering vocabulary logits. Uneven
vocabulary shards are supported.

For optional fused CE, install `liger-kernel>=0.8.1` and set
`tensor_parallel.vocab_parallel_ce_backend` to `"liger"` alongside
`vocab_parallel_lm_head`. The default remains `"torch"`, with no Liger dependency.
The Liger backend accepts nonempty accelerator logits in FP32, FP16, or BF16 with
equal vocabulary shards behind an explicit tensor-parallel group, on any accelerator
whose Triton support the DeepSpeed accelerator reports. Uneven shards, a missing
tensor-parallel group, and unsupported layouts use the PyTorch backend on every TP
rank. This fuses CE, not the linear projection: local logits are still
materialized. Liger supports one first-order backward per forward; retained-graph
second backward and higher-order gradients raise an error rather than reusing
its overwritten gradient buffer. Select `"torch"` for those workloads.

To avoid materializing the local logits as well, select `"fused_linear"`, which
fuses the head projection into the loss; see
[Fused Projection and Loss](#fused-projection-and-loss).

Only an `nn.Linear` whose final name segment is `lm_head` or `embed_out` is
supported. With `vocab_parallel_lm_head: true`, if no such head exists,
initialization fails instead of quietly falling back to an ordinary gathered
head. When `partition_config` or a
HuggingFace `tp_plan` also describes that head, `vocab_parallel_lm_head` takes
precedence and a warning names the superseded partitioning.

Models that tie the output head to the input embedding (`tie_word_embeddings`)
are also supported: DeepSpeed detects the shared `nn.Embedding` and vocabulary-
shards it jointly with `lm_head`, including all registered aliases of the
embedding and distinct embedding modules sharing the same weight. These modules
keep reading from and accumulating gradients into a single physical, per-rank-sharded weight
`Parameter` instead of falling back to a gathered, replicated head. This also
covers the HuggingFace `tp_plan` `embedding_rowwise` style that newer
`transformers` releases inject for tied-embedding models. That style
automatically enables the same vocabulary-parallel embedding/head path when
`vocab_parallel_lm_head` is omitted or `null`, so no separate enable flag is
required. This returns rank-local `outputs.logits`; set
`vocab_parallel_lm_head: false` to opt out and keep the replicated tied
embedding/head with full-vocabulary logits. Tied models whose plan
does not contain `embedding_rowwise` retain the previous replicated behavior
unless the flag is enabled explicitly. A conflicting explicit
`partition_config` spec on the tied embedding is likewise superseded, with a
warning.

Vocabulary-parallel embeddings preserve `padding_idx` gradient suppression and
Gemma3's scaled-embedding forward behavior. Other custom embedding forwards and
the `max_norm`, `scale_grad_by_freq`, and `sparse` options are unsupported.
Implicit automatic sharding checks compatibility before mutating weights; an
unsupported embedding, missing or unwritable loss hook, empty vocabulary shard,
or ambiguous output head retains the replicated embedding/head and logs a
warning. Explicit `true` requests raise instead of falling back. Tied embeddings
retain the full vocabulary shape in universal-checkpoint metadata, including
uneven shards.

With `compile.deepcompile: true` and `"autotp"` in `compile.passes`, automatic
sharding from `embedding_rowwise` is disabled: the tied embedding and output
head remain replicated with gathered logits, while the other supported layers
are still tensor-parallel. An explicit `vocab_parallel_lm_head: true` request
is not downgraded; vocabulary-parallel embeddings are not supported by the
AutoTP compile pass.

This option requires a model with a writable `loss_function` hook. The head's
vocabulary must also produce a nonempty shard on every TP rank; smaller
vocabularies or a grain size that leaves empty shards trigger the compatibility
behavior above instead of leaving ranks with empty logits. An explicit `true`
flag or a supported tied HuggingFace `embedding_rowwise` plan entry triggers this path. A
plain `colwise` `lm_head` specification with local output keeps the previous
behavior of returning rank-local logits without installing the distributed
loss.

The lower-level `vocab_parallel_cross_entropy` API also accepts an explicit
sequence-parallel group. With `reduction="none"`, callers may return local token
losses or gather them along sequence dimension 0. `sum` and `mean` reduce over
the supplied SP group. TP and SP may be combined with explicit orthogonal
process groups, but AutoTP does not currently construct a combined TP x SP mesh
automatically.

Gathered sequence losses have two backward conventions. The general
`vocab_parallel_cross_entropy(..., gather_sequence_loss=True)` API sums the
gradient contributions from every SP rank before returning each rank's local
slice. The compatibility wrapper `vocab_sequence_parallel_cross_entropy`
preserves its legacy behavior and returns only the corresponding local slice of
the gathered loss gradient. New callers that consume or reduce the gathered
loss on every SP rank should use the general API; existing callers can retain
the wrapper without changing their gradient scale. Both gathered forms require
an explicit `sp_group`.

Under DeepSpeed's Ulysses sequence-parallel engine, the installed loss must keep
its default sequence-parallel settings (no `sp_group`): the engine aggregates
each shard's mean itself, weighted by the shard's valid-token count, so an
additional SP reduction would double-count tokens. Pass an `sp_group` only when
this loss is the sole aggregation over a manually constructed TP x SP mesh.

### Untied Input Embedding

`vocab_parallel_lm_head` shards an input embedding only when it is tied to the
output head. An untied input embedding stays replicated on every TP rank (for
example Qwen2.5-72B's 152,064 x 8,192 embedding weight is 12% of each GPU's
parameters at TP 8). Set `vocab_parallel_embedding` to shard it along the
vocabulary as well:

```json
"tensor_parallel": {
    "autotp_size": 8,
    "vocab_parallel_embedding": true
}
```

Each rank keeps 1/tp of the rows, looks up the tokens that fall in its rows, and
the partial results are summed over the tensor-parallel group. The model must
return an `nn.Embedding` from `get_input_embeddings()`. The option applies on all
three partitioning paths (HuggingFace `tp_plan`, `partition_config` or
`preset_model`, and the heuristic path) and to models built under
`deepspeed.zero.Init`.

A tied embedding is sharded with its output head instead. When the head is
vocabulary-parallel (`vocab_parallel_lm_head`) or row-parallel, the embedding
already shares the head's shard and the option changes nothing. When the head
stays replicated, the option raises an error rather than untie the embedding from
its output head.

The option also raises an error in two cases: when a `partition_config` spec
already partitions the embedding, and when the DeepCompile `autotp` pass is
enabled, because that pass does not support vocabulary-parallel embeddings.

### Fused Projection and Loss

The vocabulary-parallel loss above still materializes `[tokens, vocab / tp]`
logits on every rank. `vocab_parallel_linear_cross_entropy` fuses the LM-head
projection into the loss. Forward processes tokens in chunks and keeps only
per-token softmax statistics; backward recomputes the logits one vocabulary block
at a time. Only one block of logits is alive at a time:

```python
from deepspeed.sequence.linear_cross_entropy import vocab_parallel_linear_cross_entropy

head = model.lm_head  # VocabParallelLinear
hidden = model.model(input_ids).last_hidden_state[:, :-1]
loss = vocab_parallel_linear_cross_entropy(hidden,
                                           head.weight,
                                           labels[:, 1:],
                                           bias=head.bias,
                                           tp_group=head.mp_group,
                                           vocab_start_index=head.vocab_start_index,
                                           vocab_end_index=head.vocab_end_index)
```

The call replaces both `head(hidden)` and the loss: it all-reduces the hidden
gradient over the TP group in backward, as the column-parallel head would. It
supports `none`, `sum` and `mean` reductions. Tokens whose target is
`ignore_index` (prompt and padding positions) are dropped before the
projection, so they cost neither GEMMs nor collectives. `chunk_size` (tokens per
forward chunk; backward uses vocabulary blocks of the same size) trades peak
memory for speed; by default each FP32 logits block is about the size of the
hidden states, but at least 256 tokens so that the projection GEMMs stay efficient.

#### Using the fused loss from a HuggingFace forward

Set `vocab_parallel_ce_backend` to `"fused_linear"` to use this loss for the
HuggingFace causal-LM forward:

```json
{
    "bf16": { "enabled": true },
    "zero_optimization": { "stage": 1 },
    "tensor_parallel": {
        "autotp_size": 2,
        "vocab_parallel_lm_head": true,
        "vocab_parallel_ce_backend": "fused_linear"
    }
}
```

When the model is called in training mode with `labels`, the vocabulary-parallel
head hands its input to the installed `loss_function` instead of projecting it,
and the loss runs the fused projection. `outputs.loss` is unchanged
(`num_items_in_batch` is honored), but `outputs.logits` has a last dimension of
0 because no logits are materialized. In eval mode, or without `labels`, the
head returns the rank-local logits as with the `"torch"` backend.

The HuggingFace `Trainer` needs no code changes: it reads
`tensor_parallel.autotp_size` from the DeepSpeed config passed as
`TrainingArguments(deepspeed=...)` and calls `deepspeed.tp_model_init` before
`deepspeed.initialize`, so the vocabulary-parallel options above apply. For
Qwen2.5-0.5B (151,936-token vocabulary, tied embeddings) with `Trainer`, TP=2,
ZeRO-1, BF16, gradient checkpointing, 4 x 2,048 tokens per micro-batch with
half of each sequence masked as prompt, on two GPUs:

| `tensor_parallel` setting | Peak memory per rank | Step time (2x NVIDIA L20) | Step time (2x Intel Arc Pro B70) |
| --- | --- | --- | --- |
| `vocab_parallel_lm_head: false` (gathered logits) | 18,860 MiB | 558 ms | 715 ms |
| `vocab_parallel_ce_backend: "torch"` | 13,201 MiB | 514 ms | 653 ms |
| `vocab_parallel_ce_backend: "liger"` | 8,456 MiB | 477 ms | - |
| `vocab_parallel_ce_backend: "fused_linear"` | 5,200 MiB | 467 ms | 590 ms |

Peak memory is from the L20 runs; the B70 runs are within 20 MiB. Loss and
gradient norms match across all settings.

Limitations of the `"fused_linear"` backend:

* Code that reads `outputs.logits` from a training forward with `labels`
  receives an empty tensor. Compute such metrics in eval mode, or use the
  `"torch"` backend.
* Models that soft-cap or rescale the logits after the head (for example
  `final_logit_softcapping`, `logit_scale` or `logits_scaling` in the config)
  are rejected, because the fused loss never sees those logits.
* ZeRO stage 3 and the DeepCompile AutoTP pass are rejected.
* Under DeepSpeed Ulysses / ALST, the model is called with `shift_labels`
  instead of `labels`, so the forward returns local logits and the
  sequence-parallel loss path applies.

With any vocabulary-parallel backend, `outputs.logits` (when present) holds only
this rank's vocabulary shard. Callers that compute their own loss from the
logits or from `lm_head.weight` therefore see partial vocabularies. This
includes `Trainer` with `label_smoothing_factor`, and TRL trainers that patch
the forward with their own fused LM head (`SFTTrainer` and `GRPOTrainer` since
TRL 1.15). Use the vocabulary-parallel ops below, or keep
`vocab_parallel_lm_head: false`, for those workloads.


### Log-probabilities, Entropy, KL, and JSD on Sharded Logits

RL and on-policy distillation losses can consume the local logits shard
directly through `deepspeed.ops.triton_ops.vocab_parallel_ops`, so they never
all-gather the full vocabulary:

```python
from deepspeed.ops.triton_ops.vocab_parallel_ops import (vocab_parallel_entropy, vocab_parallel_jsd,
                                                         vocab_parallel_kl_div, vocab_parallel_logprobs)

head = model.lm_head  # VocabParallelLinear installed by vocab_parallel_lm_head
shard = dict(tp_group=head.mp_group)
ids = dict(vocab_start_index=head.vocab_start_index, vocab_end_index=head.vocab_end_index, **shard)
student_logits = model(input_ids).logits  # [batch, seq, local_vocab]

# Policy-gradient losses: log-probabilities of the sampled tokens, plus entropy.
token_logprobs = vocab_parallel_logprobs(student_logits, sampled_ids, **ids)
token_entropy = vocab_parallel_entropy(student_logits, **shard)

# Dense distillation against an identically sharded teacher.
token_kl = vocab_parallel_kl_div(student_logits, teacher_logits.detach(), reverse=True, **shard)

# Generalized JSD over the full vocabulary, without gathering its shards.
token_jsd = vocab_parallel_jsd(student_logits, teacher_logits.detach(), beta=0.5, **shard)

# Distillation from a teacher that only provides top-k (logprob, id) pairs.
student_topk = vocab_parallel_logprobs(student_logits, teacher_topk_ids, **ids)
token_kl = (teacher_topk_logprobs.exp() * (teacher_topk_logprobs - student_topk)).sum(-1)

loss = (token_kl * mask).sum() / mask.sum()
```

Every op returns an fp32 per-token tensor that is identical on all TP ranks;
masking and reduction are left to the caller. `vocab_parallel_logprobs` accepts
one token id per position or a trailing top-k dimension, and returns 0 for
`ignore_index`. `vocab_parallel_kl_div` computes `KL(teacher || student)` by
default and `KL(student || teacher)` with `reverse=True`; apply any temperature
to both logits before calling. Teacher and student logits must use the same TP
group and vocabulary sharding.

`vocab_parallel_jsd` computes `(1-beta) * KL(student || mixture) + beta * KL(teacher || mixture)`,
where `mixture = (1-beta) * student + beta * teacher` refers to globally normalized probabilities.
For compatibility with `generalized_jsd_loss`, `beta=0` instead selects forward KL and `beta=1`
selects reverse KL; these endpoint conventions are not the continuous limits of the interior
JSD expression. Gradients flow to both models unless the teacher logits are detached.
Temperature is applied to the input logits by the caller; no temperature-squared factor is
added automatically. Top-k restriction and pointwise clipping are not supported.

Each op saves only its inputs and per-token statistics, and recomputes the
softmax in bounded row chunks during backward. Its peak activation memory is
therefore a small multiple of the local logits shard instead of the several
fp32 copies that an equivalent composition of PyTorch ops keeps alive.
When Triton is available and the logits are on a CUDA or ROCm GPU,
each pass over the logits runs in a fused Triton kernel that keeps no fp32 copy of the shard; other devices
use an eager implementation with the same
semantics. The entropy and KL forward passes read each logit once, and a slice
along the sequence, such as the next-token shift `logits[:, :-1]`, is read in
place rather than copied.
Interior-beta JSD has fused Triton statistics, divergence and backward kernels, with
bounded eager row chunks as fallback. Its statistics kernel reads student and teacher
together; after global normalization a second pass computes both KL-to-mixture
expectations, packed into one SUM all-reduce. Unlike KL, the nonlinear mixture requires
this second forward pass. Backward recomputes probabilities in registers and writes
only the requested gradients, without extra TP communication.
JSD also enables these kernels on XPU when an active Intel Triton backend is installed,
without changing the accelerator-wide Triton flag or the dispatch of existing ops.
It still consumes materialized local logits; this is not fused-linear JSD and does not
automatically integrate with TRL or the OPSD example.

### Streamed Per-Token Scoring

`vocab_parallel_linear_logprobs` computes selected-token log-probabilities and
optional entropy directly from hidden states and resident LM-head parameters.
Unlike the logits-based ops above, it tiles the projection over both tokens and
the local vocabulary, and recomputes tiles in backward. A boolean position mask
skips unscored positions **before** the LM-head projection; prompt and tool-output
tokens must still be processed by the backbone as context.

```python
from deepspeed.sequence.linear_logprobs import vocab_parallel_linear_logprobs

head = model.get_output_embeddings()
hidden = model.get_decoder()(input_ids=input_ids, attention_mask=attention_mask,
                             use_cache=False).last_hidden_state
targets = input_ids[:, 1:]
score_mask = loss_mask[:, 1:].bool()  # True only for model-generated target tokens
logprobs, entropy = vocab_parallel_linear_logprobs(
    hidden[:, :-1], head.weight, targets,
    bias=head.bias,
    position_mask=score_mask,
    tp_group=head.mp_group,
    vocab_start_index=head.vocab_start_index,
    vocab_end_index=head.vocab_end_index,
    temperature=1.0,
    return_entropy=True,
    chunk_size=256,
    vocab_chunk_size=8192,
)
# Illustrative policy-gradient objective; advantages come from the trainer.
loss = -(logprobs * advantages[:, None]).sum() / score_mask.sum().clamp_min(1)
```

The function returns `(logprobs, entropy_or_None)` with FP32 tensors shaped like
`targets`. Masked and `ignore_index=-100` positions return zero and have zero
scoring gradient, including an entirely masked batch. There is no implicit
causal shift or loss reduction. Projection dtype follows autocast, or the
promoted hidden/weight dtype otherwise. Only first-order derivatives are supported.

Pass the original decoder hidden states, not the output of the head's
TP input-gradient mapping: this primitive replaces the head and all-reduces its
hidden gradients itself. Every TP rank must score identical positions and target
IDs with the same options and backpropagate the same loss. Uneven and empty local
vocabulary shards are accepted with explicit contiguous bounds, provided the
global vocabulary is nonempty. `tp_group=None` means local scoring, not the
distributed world group.

This opt-in API supports plain resident linear heads, not ZeRO-3 parameters,
quantized heads, sequence-sharded hidden states or automatic model-forward
replacement. It computes the full-vocabulary distribution after temperature;
it does not apply model-specific soft-capping, top-k/top-p filtering or repetition
penalties. Recorded rollout log-probabilities are interchangeable with these
scores only under an explicitly matched probability contract, and incremental
decode can still differ numerically from a training forward.

The implementation uses bounded PyTorch tiles and reuses the fused CE path's
projection and FP32 gradient-accumulation helpers. This is not a fused GRPO loss,
and does not automatically integrate with a rollout engine or external trainer.
Avoid wrapping its projection in another checkpoint solely to recompute the
same tiles. Smaller tiles trade memory for additional GEMMs and kernel launches;
measure whole-step memory and throughput before choosing sizes.

Contact: [@jinyouzhi](https://github.com/jinyouzhi).

## Custom Patterns

If you are training a custom model, define regex-based patterns and partition rules in `tensor_parallel.partition_config`:

```json
{
    "tensor_parallel": {
        "autotp_size": 4,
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
    }
}
```

## Custom Layer Specifications

For models not covered by presets, define custom layer specs:

```json
{
    "tensor_parallel": {
        "autotp_size": 4,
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
    }
}
```

### Fused Layers with Unequal Sub-parameters (GQA)

For Grouped Query Attention with different Q/K/V sizes:

```json
{
    "tensor_parallel": {
        "partition_config": {
            "layer_specs": [
                {
                    "patterns": [".*\\.qkv_proj\\.weight$"],
                    "partition_type": "column",
                    "shape": [[q_size, kv_size, kv_size], -1],
                    "partition_dim": 0
                }
            ]
        }
    }
}
```

## Inspecting the parallel layout

When multiple training engines share a process, query each engine directly.
For example, to identify the first rank of your tensor-parallel group:

```python
layout = engine.get_parallel_layout()
tp_source = layout.tp.ranks[0]
print(layout.tp.rank, layout.tp.world_size, layout.dp.ranks)
```

With four ranks and AutoTP size 2, global rank 3 normally sees TP members
`(2, 3)` and DP members `(1, 3)`. Its local rank is 1 in both groups.
An external MPU can supply a different order. The snapshot preserves that
order and holds no process-group handles. This query supports dense DP and TP
and raises `NotImplementedError` for sequence, pipeline or expert parallelism.

## Limitations

1. **Ranks beyond the key/value head count stay idle**: Attention heads are distributed whole, and the distribution may be uneven -- 6 key/value heads over 4 ranks becomes 2/2/1/1, and a fused QKV weight is cut on the same head boundaries rather than inside a head. With more ranks than key/value heads, for example an 8-head model at `autotp_size=16`, the surplus ranks receive no attention weights at all. The result is still correct, because those ranks contribute zeros to the row-parallel all-reduce, but they do no attention work; AutoTP logs a warning instead of replicating heads to fill them. Hidden and vocabulary dimensions do not need to be divisible by the tensor parallel size: uneven shards are carried through save, conversion and restore via per-TP-rank shapes and widths.

2. **Vocabulary-parallel LM loss requires a writable `loss_function` hook**: `vocab_parallel_lm_head` requires a model with a writable `loss_function` hook, and a vocabulary at least as large as the tensor-parallel size. Both tied and untied `lm_head`/`embed_out` heads are supported; a tied embedding is jointly vocabulary-sharded with its output head.

3. **Combined TP and SP orchestration**: The vocab-parallel loss supports explicit orthogonal TP and SP groups, but AutoTP does not currently construct a combined TP x SP process mesh automatically.

4. **Cross-topology universal restore**: Loading a universal checkpoint back into a topology with a *different* tensor-parallel degree goes through DeepSpeed's Megatron-style model-state loader, which is not AutoTP-aware; prefer same-topology restore when changing world size.

5. **Multiple engines in one process**: The first AutoTP engine creates the process-wide TP and DP groups, and `deepspeed.utils.groups.get_*` continues to return that layout. A later engine initialized in the same process with a different `autotp_size` (or without AutoTP and without an explicit `mpu`) receives its own `TensorParallelGroups` on `engine.mpu` instead of overwriting or inheriting the earlier engine's groups; pass `mpu=other_engine.mpu` to share a non-process-wide layout across engines. Engines with a non-process-wide layout cannot yet combine with a data/sequence-parallel `mesh_param`, MoE/AutoEP, the DeepCompile `autotp` pass, `hpZ`, or quantized gradients, standalone `replace_transformer_layer` (training mode) still reads the process-wide TP groups, and `init_inference` keeps its own class-level `inference_mp_group`; `save_checkpoint` raises for an engine whose tensor and data parallel groups span only part of the ranks, whose independent replicas would write the same files (tracked in [#9081](https://github.com/deepspeedai/DeepSpeed/issues/9081)).


## See Also

- [Automatic Tensor Parallelism (Inference)](/tutorials/automatic-tensor-parallelism/)
- [ZeRO Optimization](/tutorials/zero/)
- [DeepSpeed Configuration](/docs/config-json/)
