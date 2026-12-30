.. Copyright (c) DeepSpeed Team.
.. SPDX-License-Identifier: Apache-2.0
.. DeepSpeed Team

AutoEP (Automatic Expert Parallelism)
=====================================

AutoEP automatically detects MoE layers in Hugging Face models and replaces them
with EP-enabled versions, requiring zero model code changes. It follows the
pattern of AutoTP (Automatic Tensor Parallelism).

This API is separate from the explicit ``deepspeed.moe.layer.MoE`` layer API.
For the explicit DeepSpeed MoE layer API, see :doc:`moe`.

**Built-in AutoEP presets:** ``mixtral`` (Mixtral), ``qwen3_moe`` (Qwen3-MoE),
``qwen3_5_moe`` (Qwen3.5-MoE), ``deepseek_v2`` (DeepSeek-V2),
``deepseek_v3`` (DeepSeek-V3), and ``minimax_m3`` (MiniMax-M3).

The preset name means AutoEP knows the router, expert, and weight naming
patterns for that model family. Running a Hugging Face model also requires a
Transformers build that exposes the matching config/model classes,
``model.config.model_type`` value, and fused expert layout.

.. list-table:: AutoEP preset compatibility by Transformers version
   :header-rows: 1

   * - Preset
     - Minimum Transformers version
     - Notes
   * - ``mixtral``
     - ``5.0.0``
     -
   * - ``qwen3_moe``
     - ``5.0.0``
     - Also covers Qwen2-MoE when the installed Transformers build uses the
       validated fused expert layout. Qwen3-MoE classes appear in ``4.51.3``,
       but the tested ``4.x`` builds do not match the validated AutoEP layout.
   * - ``qwen3_5_moe``
     - ``5.2.0``
     - Supports text input through the text backbone or the MoE wrapper; vision input is untested;
       for performance on Qwen3.5's Gated DeltaNet layers, install optimized
       kernels. See the `Hugging Face Transformers kernel loading docs
       <https://huggingface.co/docs/transformers/kernel_doc/loading_kernels>`__
       and the `Qwen FlashQLA blog <https://qwen.ai/blog?id=flashqla>`__.
   * - ``deepseek_v2``
     - ``5.0.0``
     - ``load_balance_coeff`` / expert-bias auxiliary-loss-free load balancing
       is not currently supported; non-null values are rejected.
   * - ``deepseek_v3``
     - ``5.0.0``
     - ``load_balance_coeff`` / expert-bias auxiliary-loss-free load balancing
       is not currently supported; non-null values are rejected.
   * - ``minimax_m3``
     - ``5.15.0``
     - Requires the MiniMax-M3 text-backbone ``minimax_m3_vl_text`` model
       type. The expert MLP uses the clamped GPT-OSS activation
       (``swiglu_oai``), selected by the preset. ``load_balance_coeff`` /
       expert-bias auxiliary-loss-free load balancing is not currently
       supported; non-null values are rejected.

**ZeRO compatibility:** Stages 0, 1, and 2, plus constrained Stage 3
support. Stage 3 requires AutoEP-managed MoE layers and does not support native
DeepSpeed MoE layers, tensor model parallelism from ``mpu``, sequence
parallelism, hpZeRO secondary tensor groups, non-1 expert tensor
parallelism, or quantized gradients. AutoTP folding
(``tensor_parallel.autotp_size > 1``) works at Stage 3 as at stages 0 to 2,
including models built under ``deepspeed.zero.Init``. Stage 3 AutoEP checkpoints are saved
partition-natively in the ``zero_pp_rank_*`` shard files and support
same-topology load, module-only loads (``load_module_only``),
optimizer-state-free loads (``load_optimizer_states=False``), and Universal
Checkpoint conversion, also with AutoTP folding. Optimizer-including
Universal Checkpoint loads can
resume with a different data-parallel world size, a different ``autoep_size``,
a different ``tensor_parallel.autotp_size`` (folded or not), or any
combination, when the target ``autoep_size`` divides the model's expert count
and, with ``tensor_parallel.autotp_size > 1``, is greater than 1 (folding
requires expert parallelism).
Weights-only/module-only Universal Checkpoint loads use the converted
``fp32.pt`` parameter files and support the same data-parallel,
``autoep_size`` and ``tensor_parallel.autotp_size`` changes.

**Usage:**

.. code-block:: json

    {
        "expert_parallel": {
            "enabled": true,
            "autoep_size": 4,
            "preset_model": "mixtral"
        }
    }

Experimental regional ``torch.compile``
----------------------------------------

AutoEP can keep its router, token movement, expert computation, and collectives
in eager mode while compiling the surrounding decoder blocks with vanilla
``torch.compile``. This targets fragmented attention, normalization, residual,
and dense backward work without capturing AutoEP communication in the graph.
The path is opt-in. Enable it in the DeepSpeed configuration, then call
``engine.compile()`` after initialization:

.. code-block:: json

    {
      "compile": {
        "autoep_non_moe": true
      }
    }

.. code-block:: python

    engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        config=ds_config,
    )
    engine.compile()

The call must happen after ``deepspeed.initialize()`` so AutoEP replacement is
complete. DeepSpeed discovers each ``AutoEPMoELayer`` and regionally compiles
its direct callable parent with ``fullgraph=False`` and ``dynamic=False``.
This is usually a decoder block; a callable model root with a direct AutoEP
child is also supported. The AutoEP layer is an explicit compiler-disabled
graph break, so routing, AllToAll dispatch/combine, and expert execution remain
eager. An AutoEP layer used as the model root has no surrounding region and
is rejected.

The decoder blocks contain repeated attention, normalization, residual, and
dense work targeted by this optimization. Compiling these regions bounds the
traced code and lets structurally identical blocks reuse compiled graphs.
Modules outside the selected regions, such as top-level embeddings and the
language-model head, remain eager. They are not intrinsically incompatible
with compilation, but extending the region would need separate validation
and performance measurements. If the selected region is the model root,
its non-MoE operations are included.

``compile.autoep_non_moe`` defaults to ``false``, preserving the existing
full-model behavior of ``engine.compile()``. Setting the option alone does
not compile the model; execution stays eager until ``engine.compile()`` is
called.

The initial experimental path supports vanilla ``torch.compile`` with the
standard ``comm`` backend, sequence and pipeline parallel sizes of one, and
ZeRO stages 0, 1, and 2. Distributed performance and parity validation currently
target ZeRO stage 1. It rejects DeepEP, DeepCompile, AutoEP+AutoTP folding,
sequence or pipeline parallelism, ZeRO stage 3, optimizer or parameter offload,
compiled autograd, DeepCompile schedules, and any ``fullgraph`` or ``dynamic``
value other than ``False`` instead of silently changing the requested behavior.

**How it works:**

1. During ``deepspeed.initialize()``, AutoEP scans the model for MoE layers
   using preset-defined patterns (router name, expert name, weight shapes).
2. Detected MoE blocks are replaced with ``AutoEPMoELayer``, which uses
   grouped GEMM and AllToAll token dispatch. The accelerator may supply a
   native grouped operation; otherwise the existing PyTorch/Triton paths apply.
3. EP/EDP process groups are created automatically based on ``autoep_size``.
4. Expert parameters are marked for expert-data-parallel gradient reduction;
   router and shared-expert parameters use standard data-parallel reduction.

**Optional HiFloat8 training:**

The ``quantization.torchao.hifloat8`` section selects Linear and GroupedExperts
modules. On NPU the accelerator resolves the public TorchAO HiFloat8 config.
DeepSpeed maps the selected Linear and stateless grouped GEMM leaves to
that config and calls ``torchao.quantization.quantize_`` once. AO owns the
config parsing and GEMM handlers. DeepSpeed keeps the expert parameters,
routing, padding and activation on the expert container.

For separate gate and up projections, the ``get_grouped_mm()`` hook supplies
high-precision grouped GEMM. On NPU it uses TorchNPU autograd without a
TorchAO dependency. Unquantized experts with ``gate_up_impl="fused"`` still
require ``torch._grouped_mm``. HiFloat8 requires
BF16 parameters and currently supports ZeRO stages 0–2; quantized checkpoint
ingestion into ZeRO-3 remains unsupported.

AutoEP builds permutation indices on the host when the token counts are on
the CPU or the active accelerator cannot run the fused Triton index kernel.
Otherwise, it uses the fused kernel. Both paths preserve the same expert
ordering and padding.

**Router outputs and activation checkpointing:**

Models using Hugging Face's model-level router-logit recording capture the
existing gate output; AutoEP does not compute a second projection just to
populate an unused cache. Models whose MoE blocks return router logits
directly compute them locally when constructing the return value, preserving
that return contract and its gradients. No router-logit tensor is stored on
the layer, so checkpoint replay early-stop and exceptions cannot leave a
router-logit cache keeping the autograd graph alive between training steps.

**Routing replay (opt-in):**

AutoEP normally selects experts on every forward. A ``RoutingReplay`` object
can instead record those IDs for activation-checkpoint recomputation or accept
IDs captured by a rollout worker. During replay, the router skips expert and
group top-k selection, then evaluates the current gate for the stored IDs, so
router gradients are preserved.

.. code-block:: python

    from deepspeed.moe.routing_replay import RoutingReplay, attach_routing_replay

    routing = RoutingReplay()
    attach_routing_replay(engine.module, routing)
    with routing.recording():
        loss = checkpointed_step(batch)
    with routing.replaying():
        loss.backward()

For rollout routes, call ``set_replay_data(layer_name, selected_experts)`` with
an integer ``[tokens, top_k]`` tensor before the training forward. This external
route path covers that forward; it does not retain rollout routes for a later
activation-checkpoint recomputation. The layer names are the names returned by
``model.named_modules()`` after AutoEP replacement. The replay object belongs to
one model; create a separate object for actor and reference models. The tensor
must follow the flattened token order used by the training forward; this API
does not remap packed or sequence-parallel routes. Recorded checkpoint queues
are consumed in the same layer and micro-batch order in which they were
recorded, so callers using interleaved checkpoint segments should provide
per-forward route tensors instead. Attach replay only to routers whose forwards
will be replayed; unused recorded queues are not automatically discarded.

**Communication backend (optional):**

The expert AllToAll can be carried by `DeepEP <https://github.com/deepseek-ai/DeepEP>`__
instead of the default collectives. This is opt-in and off by default; jobs
that set nothing keep the existing path unchanged.

.. code-block:: json

    {
      "expert_parallel": {
        "enabled": true,
        "autoep_size": 8,
        "comm_backend": "deepep",
        "comm_num_sm": 12,
        "comm_qp_margin": 4,
        "comm_max_tokens_per_rank": 4096
      }
    }

- ``comm_backend``: ``"comm"`` (default) uses ``deepspeed.comm`` collectives;
  ``"deepep"`` uses DeepEP's dispatch and combine kernels.
- ``comm_num_sm``: SMs given to communication. Default 12.
- ``comm_qp_margin``: RDMA queue pairs reserved beyond one per SM. Default 4.
- ``comm_max_tokens_per_rank``: largest per-rank token count the job will
  produce, which is ``micro_batch_size * seq_len`` when sequences are padded to
  a fixed length. Required when ``comm_backend`` is ``"deepep"`` because the
  DeepEP buffer is sized statically and must use the same capacity on every
  rank. A batch that exceeds it is an error.

For ``autoep_size > 1``, DeepEP receives the router output directly, bypassing
the collective backend's sorting, token expansion, and split-count exchange.
Shared experts and router-logit outputs retain the same behavior. The EP
communicator is initialized once before each layer's first DeepEP buffer is
constructed, including when the caller supplied a lazily initialized process
group. This initialization does not run on subsequent forwards. The standard
``comm`` and ``autoep_size=1`` paths are unchanged.

Received rows and routing weights are passed through without a prefix slice
when their buffers already contain exactly the arrived rows. Overallocated
buffers are still trimmed independently to the handle's row count. This avoids
redundant slice-gradient zero-fills and copies during checkpoint recomputation;
it changes neither row weighting nor DeepEP's communication volume.

Both reentrant and non-reentrant activation checkpointing are supported with
DeepEP. The order in which DeepEP delivers rows depends on arrival timing, and a
non-reentrant checkpoint keeps the forward pass's autograd nodes, together with
the dispatch handle they hold. A non-reentrant recompute therefore repeats the
forward's dispatch on that handle rather than dispatching afresh, so the expert
activations it restores are in the order the backward expects. A recompute is
matched to its forward pass by requiring each micro-batch to run backward before
the layer's next forward, as gradient accumulation does; a recompute that could
belong to more than one live forward pass raises an error rather than guessing.
This also rejects interleaving a retained graph with a newer forward, even if
the retained graph has already been replayed once. Repeating backward on one
retained graph without another live forward remains supported. An inner
non-reentrant checkpoint nested under a reentrant checkpoint records its fresh
graph-building dispatch during the outer backward and reuses that layout for
the inner recompute.
Use reentrant checkpointing for schedules that run several forwards before their
backwards. With PyTorch's default early stop, a non-reentrant recompute ends once
the expert activations are restored, so it does not repeat the combine when
nothing after the combine in the checkpointed region saves activations, for
example a layer without shared experts.

On 16 H100s across two nodes, replaying routing captured from real training,
DeepEP reduced payload AllToAll time from roughly 100 ms to 48 ms per step. A
full SFT step on Qwen3.5-MoE went from roughly 325 ms to 266 ms, a 1.2x speedup
that removes about 18% of the step, reproduced across two independent jobs
(1.21x and 1.24x). Both backends are measured in the same job, on the same pods
and alternating, since the same measurement varied by a quarter between jobs;
the figures are medians rather than single observations, and DeepEP's own
median moved by 0.3% between the two jobs while the collective baseline moved
by 2.5%. The advantage grows with routing imbalance: at the most skewed
step measured, the collective path degraded to 116 ms while DeepEP stayed flat.

Within one model, all MoE layers that agree on EP group, expert count, top-k,
hidden size, capacity, ``comm_num_sm`` and ``comm_qp_margin`` share a single
DeepEP buffer, which is every layer of a normal model. A buffer reserves fabric
resources that are not reported as device memory and that run out: measured on
32 H100s across four nodes, the twenty-eighth buffer per rank fails inside
``ncclDevCommCreate``, so one buffer per layer put a 27-layer ceiling on the
backend there. Buffers are also slow to build, about 15 seconds each on 16
H100s and 22 on 32, so sharing removes minutes of startup as well. The buffer is
released once the last layer holding it is torn down.

Sharing stops at the model. Two models converted separately get their own
buffers even on the same EP group with identical geometry, because they are
driven independently: an actor and a frozen reference model in a reinforcement
learning loop need not reach their MoE layers in any fixed order relative to
each other, and a shared DeepEP communication context would make that order
matter. The cost is one extra buffer per model against a ceiling of 27.

``comm_num_sm`` matters because communication competes with the expert GEMM for
SMs. The default of 12 was chosen by measuring whole steps: 8 SMs gave a median
297.9 ms against 265.4 ms at 12, and larger budgets were slower again.
``comm_qp_margin`` exists because DeepEP's automatic queue-pair count assumes
it is alone on the fabric, which exhausts the queue pairs ZeRO and the
data-parallel groups have already claimed in a training step.

**Fused gate and up projections (experimental):**

The grouped experts compute two projections of the same input, ``gate`` with
``w1`` and ``up`` with ``w3``, before the expert activation. ``gate_up_impl``
selects whether they run as two grouped GEMMs or as one:

.. code-block:: json

    {
      "expert_parallel": {
        "enabled": true,
        "autoep_size": 8,
        "gate_up_impl": "fused"
      }
    }

``"separate"`` (default) keeps the existing two GEMMs. ``"fused"`` concatenates
``w1`` and ``w3`` on each call and runs one ``torch._grouped_mm`` with twice the
output columns. The activation then reads the two halves of that output in
place: ``swiglu`` uses a Triton kernel, and the other forms run their usual
expression on views of the halves. The parameters are not changed, so
checkpoints, universal checkpoints, expert tensor parallelism and optimizer
state, including Muon's per-expert treatment of ``w1`` and ``w3``, see the same
layout as before.

The forward expression and parameter-gradient semantics are unchanged. Exact
output and weight-gradient equality was observed in the tested H100 cases,
not guaranteed for all GEMM backends, shapes or hardware. In the
backward pass, one input-gradient GEMM accumulates both projections in FP32,
where ``"separate"`` adds two results rounded to the input dtype, so the input gradient can differ in
the last bits. The numerical regression compares relative L2 errors with an
FP64 reference using the same represented BF16 parameters; it does not claim
universal bitwise equivalence or accuracy improvement.
Forward and parameter-gradient checks use the grouped-GEMM tests' existing
BF16 bound (2% relative plus 2% of the reference tensor's maximum magnitude).
The clamped activations' parameter gradients use an independent dense BF16
reference because rounding a projection across the clamp boundary changes
its derivative discontinuously; smooth forms use the FP64 reference.
The input-gradient relative-L2 bound is unchanged. Cross-algorithm training
checks allow the same rounding scale, while reloading each parameter and
optimizer momentum tensor must still preserve its saved values exactly.

The packed SwiGLU Triton path supports first-order gradients only:
``create_graph=True`` raises instead of silently dropping its second derivative.
Forward and backward launch on the input device's current stream, restoring
the caller's device. Other activations keep their existing eager expression.

Most of the saving is in the backward pass: one input-gradient GEMM instead of
two, and no separate addition. On Qwen3-30B-A3B with 8 H100s (expert parallel
size 8, micro-batch 4, 16 accumulation steps, sequence length 4096, DeepEP and
reentrant activation checkpointing), a full optimizer step went from 22.02 s to
21.60 s (-1.9%) in two pairs using an equivalent benchmark prototype in the
same allocation, with unchanged peak
allocated memory and about 0.4 GB more reserved memory.

``"fused"`` is rejected, rather than silently ignored, when the experts would
not run ``torch._grouped_mm``: with ``use_grouped_mm=false``, or on devices that
select the Triton grouped GEMM (compute capability below 9.0) unless
``disable_triton_grouped_mm=true``.

**Overlapping expert weight gradients with the DeepEP backward (experimental):**

In the backward pass, the experts compute their input gradient (dX), which
DeepEP then combines back to the ranks the tokens came from, and their weight
gradients (dW). The two are independent, but normally run one after the other:
a grouped GEMM's backward computes dX and dW together, before the combine
starts. ``overlap_weight_grad`` runs them side by side:

.. code-block:: json

    {
      "expert_parallel": {
        "enabled": true,
        "autoep_size": 8,
        "comm_backend": "deepep",
        "comm_max_tokens_per_rank": 16384,
        "gate_up_impl": "fused",
        "overlap_weight_grad": true
      }
    }

The expert backward returns dX at once and leaves its dW GEMMs in a slot. The
DeepEP dispatch, which takes the expert weights as extra inputs, launches its
backward combine of dX on DeepEP's stream, runs the dW GEMMs on the compute
stream, waits for the combine, and returns dW through autograd, so ZeRO's
gradient handling is unchanged. ``torch._grouped_mm`` launches persistent
kernels sized to every SM, which would leave the combine nowhere to run, so the
dW GEMMs are launched with ``comm_num_sm`` SMs withheld through PyTorch's
experimental SM carveout, restored immediately afterwards.
The asynchronous combine is waited on even if a weight-gradient GEMM raises.
Frozen expert weights omit their dW GEMMs and return no gradient. With fused
gate+up, the shared dW GEMM is omitted only when both projections are frozen.

The same gradient products autograd forms for ``torch._grouped_mm`` run in a
different schedule; exact numerical equality across algorithms or hardware
is not guaranteed. This path supports first-order gradients only and rejects
``create_graph=True`` rather than constructing an incomplete derivative.

On Qwen3-30B-A3B with 8 H100s (expert parallel size 8, micro-batch 4, 16
accumulation steps, sequence length 4096, reentrant activation checkpointing,
``gate_up_impl="fused"``), a full optimizer step went from 21.57 s to 21.10 s
(-2.2%) in two pairs measured in the same job; overlapping without the SM
carveout recovered only -0.7%. A kernel profile showed DeepEP running alongside
the grouped GEMMs for 1.3 s of the step, against none before. Peak allocated
memory was unchanged and reserved memory about 0.7 GB higher.

``overlap_weight_grad`` is rejected, rather than silently ignored, unless
``comm_backend="deepep"`` with ``autoep_size > 1``, the experts run
``torch._grouped_mm`` (``use_grouped_mm=true``, and
``disable_triton_grouped_mm=true`` on devices that select the Triton grouped
GEMM), ZeRO stage is 1 or 2 (not 0 or 3), and PyTorch provides both
``torch._C._get_sm_carveout_experimental`` and
``torch._C._set_sm_carveout_experimental``.

**Staging expert weight gradients across microbatches (experimental):**

With hundreds of experts, or with small microbatches, each expert receives few
rows per backward. The weight-gradient GEMMs (dW) then write three full-size
gradients for a handful of rows each, and autograd adds each of them to the
accumulated gradient: the backward is bound by memory bandwidth over the expert
weights' footprint, not by arithmetic. ``deferred_dw_flush_period`` runs those
GEMMs once for several backward passes instead:

.. code-block:: json

    {
      "gradient_accumulation_steps": 16,
      "expert_parallel": {
        "enabled": true,
        "autoep_size": 8,
        "deferred_dw_flush_period": 8,
        "deferred_dw_rows_per_expert": 256
      }
    }

A backward that stages computes the experts' input gradient as usual, copies
the rows the dW GEMMs read (the expert input, the activation output and their
gradients, without alignment padding) behind each expert's cursor in a
per-layer staging buffer, and returns no expert weight gradient. A flush
gathers the staged rows of all experts, runs the dW GEMMs once over them and
returns the result through autograd. It runs:

* in one backward of every ``deferred_dw_flush_period``;
* in the backward that closes a gradient accumulation window, which the engine
  marks, so no staged row outlives the optimizer step it belongs to.
  ``engine.step()`` raises if rows are still staged at a boundary.

When the rows of a backward do not fit behind an expert's cursor, the dW GEMMs
run early over the staged rows to empty the buffer, without moving the period,
and a backward that does not fit even an empty buffer computes its own dW at
once. Either result is held, at the size of the expert weight gradients, and
returned by the next flush. Which backward returns expert weight gradients
therefore depends only on the count of backward passes, not on the routing:
ranks that hold replicas of the same experts receive different rows, and ZeRO
stages 2 and 3 reduce a gradient across them in the backward that returns it.

Gradient reduction, clipping and the optimizer see what they saw before: the
sum over the window. Between flushes the expert weights have no new
gradient. The sum is formed in one GEMM rather than by adding per-backward
results, so values differ by floating-point summation order; in bf16 the
staged sum was the closer of the two to an fp64 reference in every measured
case.

Each MoE layer on each rank holds ``local experts * deferred_dw_rows_per_expert``
rows of ``2 * hidden + 3 * intermediate`` values in the compute dtype for as
long as it trains. ``deferred_dw_rows_per_expert`` defaults to ``0``, which
sizes the buffer on the first backward to ``deferred_dw_flush_period`` times
the larger of that backward's busiest expert and twice its mean rows per
expert.

Whether this helps depends on the rows each expert receives per backward. On one
H200 (PyTorch 2.8.0, bf16), timing only the grouped expert MLP's forward and
backward for 128 local experts with hidden size 2048 and intermediate size 768
(``gate_up_impl="fused"``), evenly routed, over windows of 8 backward passes:

==================  ===========  ===========  ===========  ====================
Rows per expert     period 2     period 4     period 8     Staging at period 8
==================  ===========  ===========  ===========  ====================
8                   1.22x        1.49x        1.68x        0.20 GiB
32                  1.21x        1.46x        1.63x        0.78 GiB
128                 1.06x        1.23x        1.34x        3.13 GiB
512                 0.80x        0.86x        0.88x        12.50 GiB
==================  ===========  ===========  ===========  ====================

Speedups are against the same module without staging; values below 1 are
slowdowns. These are module-level timings, not end-to-end training steps, and
no convergence run has been done with this option yet.

``deferred_dw_flush_period`` above ``1`` is rejected, rather than silently
ignored, unless the experts run ``torch._grouped_mm`` (``use_grouped_mm=true``,
and ``disable_triton_grouped_mm=true`` on devices that select the Triton
grouped GEMM) and ``managed_gradient_accumulation`` is on. It cannot be
combined with ``overlap_weight_grad``, AutoEP+AutoTP folding, ZenFlow or
DeepCompile. It supports first-order gradients only. It runs with ZeRO stages
0 to 3; optimizer and parameter offload have not been validated with it.

**DeepEP row weighting implementation (experimental):**

DeepEP dispatch returns one received row per routed assignment and one FP32
weight per row. ``row_weighting_impl`` selects how AutoEP multiplies those rows
by their weights at the existing ``score_apply`` boundary:

.. code-block:: json

    {
      "expert_parallel": {
        "enabled": true,
        "autoep_size": 8,
        "comm_backend": "deepep",
        "comm_max_tokens_per_rank": 4096,
        "row_weighting_impl": "fused"
      }
    }

``"auto"`` (default) resolves to ``"eager"``, preserving the existing eager
expression exactly. ``"fused"`` runs a separate Triton pointwise operator for
``(rows.float() * weights).to(rows.dtype)``. It does not reduce over top-k, does
not change where BF16/FP16 rounding occurs, and does not replace DeepEP's
combine; the output remains one weighted row per received row in the same row
order.

The forward product and row gradient match eager's rounding. The FP32 gradient
of the routing weight sums the same products in a different order, so it need
not be bitwise equal to eager's; neither summation is consistently closer to
an FP64 reference. Comparisons should use gradient errors relative to the
gradient norm after backward and before optimizer clipping in ``engine.step()``.
Adam's first update can differ on the scale of the learning rate when a
near-zero gradient changes sign, even if the overall gradients agree closely.

``"activation"`` (experimental) applies the weight inside the expert
activation instead, between the experts' first projections and their down
projection: ``h = act(gate, up) * weight``. The down projection is linear and has
no bias, so this is the same mathematical function as ``"post"``, without a
separate pass over the expert output. For ``swiglu`` a
fused Triton kernel computes ``silu(gate) * up * weight`` in FP32 with one
rounding and returns the weight gradient from the same backward; other
activations compute the same product in FP32 in plain PyTorch before casting
to the projection dtype. This changes evaluation order and intermediate
rounding, including for FP32; BF16/FP16 results round at the weighted activation
instead of the weighted expert output. Bitwise equality to ``"eager"`` is not
claimed. It requires ``score_apply`` to resolve to
``"post"``, ``comm_backend="deepep"`` and ``autoep_size > 1``, and is rejected
otherwise.

Both separate and fused gate+up projections are supported. The packed SwiGLU
path reads the two projection halves in place and writes a packed gradient,
using the same weighted kernel arithmetic without copying the halves.
With ``overlap_weight_grad``, the custom expert backward returns the FP32
row-weight gradient alongside dX; only the parameter-gradient GEMMs are deferred.
This preserves the router gradient through DeepEP's async combine. The parent
option's ZeRO-stage/backend restrictions still apply.

Weighted Triton activations support first-order gradients only:
``create_graph=True`` raises. Forward and backward select the input device's
current stream and restore the caller's device. Unsupported weight shape,
dtype or device placement is rejected before launching a kernel. Weighted
projections must be 2-D ``[N, H]`` (packed ``[N, 2 * I]`` with an even width),
one weight per row. The standalone weighted backward rounds an incoming gradient
to the output dtype first, as autograd does.
The four direct weighted SwiGLU entrypoints select Triton only for CUDA
tensors. Valid CPU inputs use the eager expression even on a Triton-capable
host with the CPU accelerator selected.
Activation weighting is not yet validated with cross-backward staging
(``deferred_dw_flush_period > 1``); that combination is rejected rather than
silently ignoring either option. Existing ``overlap_weight_grad`` support
at ZeRO stages 1/2 is unchanged. Subchannel-quantized expert GEMMs
(``quantization.subchannel``) are likewise not yet validated with activation
weighting and are rejected when converting the experts.

On Qwen3-30B-A3B with 8 H100s (expert parallel size 8, micro-batch 4, 16
accumulation steps, sequence length 4096, DeepEP with 36 SMs), an equivalent
benchmark prototype cut the step by 685 ms (3.5%) against the separate
weighting pass. The rest of the stack also had the fused gate+up projection,
the backward weight-gradient overlap and the recomputed-combine skip.

``"fused"`` is rejected, rather than silently ignored, when AutoEP cannot honor
it:

- ``comm_backend`` is not ``"deepep"`` or ``autoep_size=1``, because the call
  sites exist only inside the DeepEP route;
- Triton is unavailable or the device is not a CUDA or ROCm GPU;
- rows are not bfloat16 or float16;
- weights are not FP32 ``[N, 1]`` tensors on the same CUDA device.

The operator also accepts FP16 rows, but the current DeepEP dispatch supports
BF16 rows only. Correct backward replay through DeepEP additionally requires
preserving the cached dispatch layout; that correction is independent of row
weighting. The separate MoE gradient-norm correction affects the
``FP16_Optimizer`` wrapper, which is also used by some BF16 configurations
(for example, BF16 with BF16 gradient accumulation without ZeRO).
The model-level gradient comparison samples gradients before the wrapper
computes the norm and clips them in ``engine.step()``. GPU validation applies
both independent corrections; neither is part of this opt-in change.

**Skipping the recomputed combine (experimental):**

With reentrant activation checkpointing, backward recomputes each decoder layer
only to rebuild its autograd graph, and never reads the recomputed outputs. In a
decoder layer that adds the MoE output to the residual, nothing reads the
recomputed MoE output either. ``skip_recompute_combine`` lets the DeepEP route
record the post-expert row weighting and the combine in that recompute without
running them. Their backward is unchanged: a cached dispatch on the same handle,
and the row-weighting gradients. The dispatch and the experts still run, because
backward needs their activations.

.. code-block:: json

    {
      "expert_parallel": {
        "enabled": true,
        "autoep_size": 8,
        "comm_backend": "deepep",
        "comm_max_tokens_per_rank": 16384,
        "skip_recompute_combine": true
      }
    }

On Qwen3-30B-A3B with 8 H100s (expert parallel size 8, micro-batch 4, 16
accumulation steps, sequence length 4096, DeepEP with 28 SMs), an equivalent
benchmark prototype cut the step from 20.57 s to 19.94 s (-3.1%). Gradients
matched the normal recompute within the measured numerical bounds. Peak
allocated memory was unchanged; peak reserved memory was 0.25 GB lower.
These are same-allocation prototype measurements, not a retiming of every
supported model or of this branch after upstream integration.

Recorded and normal combines share the backward context, including ownership
of the dispatch replay entry. That entry is released with its autograd graph,
so a later reentrant step cannot reuse a previous step's routing.

The skip relies on nothing reading the skipped output, so it is guarded:

- The recompute is recognized as a grad-enabled forward that runs inside a
  backward pass. Each time, AutoEP checks that the MoE layer's decoder layer is
  in training mode and has
  Hugging Face gradient checkpointing enabled with ``use_reentrant=True``, for
  example via ``model.gradient_checkpointing_enable(
  gradient_checkpointing_kwargs={"use_reentrant": True})``, and raises
  otherwise. Hugging Face does not checkpoint an eval-mode decoder, even if
  checkpointing remains configured. Such an outer recompute is rejected;
  an ordinary eval forward is unchanged.
  Transformers 5 defaults to non-reentrant checkpointing, so the
  argument is required there. A checkpoint that spans several layers would
  feed the skipped output to the next layer. Non-reentrant checkpointing and
  DeepSpeed's own checkpointing API are also rejected.
- Only presets whose decoder layer adds the MoE output straight to the residual
  are accepted: ``deepseek_v2``, ``deepseek_v3``, ``minimax_m3``, ``mixtral``,
  ``qwen3_5_moe`` and ``qwen3_moe``. Other presets are rejected at conversion.
  Any non-null ``moe_layer_pattern`` is rejected during configuration validation,
  even with an explicit or auto-detected supported preset: overriding the pattern
  changes the decoder parent, so the preset name no longer establishes its
  output-consumer contract. Leave the pattern unset or disable the skip;
  custom patterns remain supported when this option is off.
- The skipped combine returns NaN rather than uninitialized memory. If
  something outside the contract reads it in a value-dependent operation,
  it can produce non-finite outputs or gradients. The sentinel is not a
  general runtime proof that no consumer reads the value.
- It requires ``comm_backend="deepep"`` and ``autoep_size > 1``. Both
  ``row_weighting_impl`` values are supported; the recorded eager weighting
  takes autograd's own steps through the eager expression.

Requirements and limits:

- The ``deep_ep`` package must be installed. It is imported only when this
  backend is selected, so installations without it are unaffected.
- DeepEP v2 requires NCCL 2.30.4 or newer, built with GIN support. Below that
  version the transport is unavailable regardless of the network.
- DeepEP v1 (the legacy ``Buffer`` API, using NVSHMEM and IBGDA) is not
  supported.
- bfloat16 only. DeepEP's dispatch kernel takes bfloat16 rows, so selecting
  this backend for an fp16 or fp32 run is rejected rather than silently
  downgraded.
- Not compatible with folded tensor parallelism
  (``expert_tensor_parallel_size > 1``), which is rejected at setup.

**Overlapping DeepEP transfers across micro-batches (experimental):**

With a trained router the experts receive uneven numbers of rows, and every
DeepEP dispatch and combine waits for the rank that received the most. Within
one micro-batch little independent work is available to run beside those
transfers. ``MicroBatchOverlap`` runs the backward of micro-batch i together
with the forward of micro-batch i+1, layer by layer, as Megatron-LM's
``--overlap-moe-expert-parallel-comm`` does: forward layer ``k`` is paired with
backward layer ``L - 1 - k``, and each transfer of one micro-batch is queued
beside a computation of the other.

It replaces the forward and backward of one optimizer step's micro-batches; the
caller still makes the one ``engine.step()``:

.. code-block:: python

    from deepspeed.module_inject.auto_ep_microbatch_overlap import MicroBatchOverlap

    overlap = MicroBatchOverlap(engine)
    for step_batches in loader:  # the gradient_accumulation_steps micro-batches of one step
        losses = overlap.forward_backward([{"input_ids": ids, "labels": ids} for ids in step_batches])
        engine.step()

Set ``EP_AVOID_RECORD_STREAM=1`` in the environment. DeepEP reads it on every
asynchronous call: unset, it marks every tensor of an in-flight transfer as in
use by both streams, and with two micro-batches in flight the allocator cache
fragments.

Every decoder layer is recomputed in its backward, keeping only its input and
its DeepEP handle, as with full activation checkpointing; the recompute replays
the forward's dispatch layout and does not repeat the forward's combine. The
layer inputs saved for the backward live in one preallocated buffer of
``num_layers + 1`` slots, so their long lifetimes do not fragment the cache.
While a transfer is in flight, the computation beside it runs with
``comm_num_sm`` SMs withheld through PyTorch's experimental SM carveout.

On Qwen3-30B-A3B with its released weights and trained router on 8 H100s
(expert parallel size 8, micro-batch 4, 16 accumulation steps, sequence length
4096, ZeRO-2, bf16 master weights and Adam states), a step went from 32.90 s to
27.76 s (-15.6%) with 16 DeepEP SMs, against the plain accumulation loop with
64; the global loss matched within 4e-5. Peak allocated memory was 1.9 GiB lower
and peak reserved memory 1.8 GiB higher (6.4 GiB higher again without
``EP_AVOID_RECORD_STREAM=1``).

``MicroBatchOverlap`` is rejected at construction, rather than silently
ignored, for: models that are not Hugging Face causal LMs with
``model.model.layers``; layers whose ``mlp`` is not an AutoEP layer on
``comm_backend="deepep"`` with ``autoep_size > 1``; ZeRO stage 3; shared
experts, router logits (the auxiliary loss) and AutoEP+AutoTP folding; tied
embeddings; attention dropout; the layer options ``overlap_weight_grad`` and
``skip_recompute_combine``, which act inside the layer's own forward that this
schedule does not call; and ``deferred_dw_flush_period > 1`` and
``row_weighting_impl="activation"``, which change how that forward runs the
experts.

**Python cyclic GC (experimental):**

Large Python model graphs can accumulate cyclic objects during training, and a
generation-2 collection pauses one rank's Python thread, which is then exposed
as collective wait time on every expert-parallel rank. The top-level
``disable_python_gc`` option addresses this. It is process-wide rather than
AutoEP-specific, so it is documented with the general configuration options.

**Fused RMSNorm (experimental):**

RMSNorm is a model module rather than an AutoEP expert-parallel component, so
it is not configured under ``expert_parallel``. DeepSpeed provides an opt-in
installer that runs Hugging Face RMSNorm modules with fused Triton kernels:

.. code-block:: python

    from deepspeed.ops.triton_ops.fused_rms_norm import replace_rms_norm

    replaced = replace_rms_norm(model)

The installer adds a process-wide class dispatcher, with a per-instance opt-in
marker. Other instances of those classes keep their original eager forward
until explicitly selected. Shallow/deep copies and ``torch.nn.DataParallel``
replicas retain their live opt-in and use their own weights and epsilon rather
than the original receiver.
The HF module classes, Parameters and state-dict keys are unchanged.
Full-model checkpoints saved with ``torch.save(model, ...)`` can be loaded
with ``torch.load(..., weights_only=False)``. Loading clears the opt-in, so the
loaded model runs eager until ``replace_rms_norm(model)`` is called again, even
if this process already has a dispatcher installed for another instance. No
fused dispatcher needs to be serialized.

The kernels reproduce the RMSNorm expression of Llama-style models: the
variance and normalization are computed in FP32, the normalized value is cast
back to the input dtype once, and only then multiplied by the weight (gamma).
A class name ending in ``RMSNorm`` with a 1-D ``weight`` and a
``variance_epsilon`` does not imply that order: ``GptOssRMSNorm``, for one,
multiplies by the weight before the cast, and ``Olmo2RMSNorm`` moved to that
order between Transformers releases. The installer therefore replaces only
instances of the classes in ``SUPPORTED_RMS_NORM_CLASSES``: the RMSNorm
classes of Llama, Mistral, Mixtral, Phi-3, Qwen2, Qwen2-MoE, Qwen3, Qwen3-MoE,
DeepSeek-V2 and DeepSeek-V3. A module is replaced only if it still runs its
class's own ``forward`` and is at most 32768 wide, so subclasses, modules whose
``forward`` was already patched or wrapped (by another kernel installer or by
an earlier call) and wider norms are left alone. Replaced modules keep their
own weight Parameter and ``variance_epsilon``. The return value is the number
of modules replaced: 193 for Qwen3-30B-A3B, four per decoder layer plus the
final norm.

A replaced module runs the kernels when its input and weight are bfloat16 or
float16 CUDA tensors of the same dtype and Triton is available. For any other
input it runs its class's own eager forward, so the result is exactly eager's,
and logs a warning once. The installer can therefore run before the model is
moved to the GPU. ``fused_rms_norm(hidden, weight, eps)`` in the same module
applies the kernels directly and raises on unsupported inputs instead.

Where the kernels run, results are not bitwise identical to eager RMSNorm: the
kernels' FP32 reductions sum in a different order, so a small fraction of
outputs and gradients differ in their last bits.

For norms at most 128 wide, the fused kernels schedule several rows per
program and combine the input- and weight-gradient reads in backward. Small
inputs cap the row tile at the next power of two of their row count, so a
single row does not instantiate a full 4096-element tile. Larger inputs keep
the existing tile size. Wider norms retain the one-row kernels. The numerical
tests do not require bitwise equality with eager. For input gradients they
allow at most 8 ULPs or an absolute error of 1e-7 per element, and for weight
gradients at most 8 ULPs or two rounding steps of the column's largest product,
since near-zero results can have large ULP distances after cancellation. At
least 95% must still be within one ULP.
At width one, the pre-gamma input derivative in exact arithmetic is
``eps / (x**2 + eps)**(3/2)``, which is nonzero when ``eps > 0``. With a
very small epsilon and large ``abs(x)``, low-precision rounding can hide this
gradient; width-one tests use a measurable positive epsilon and an FP64
reference rather than assuming the derivative is zero.

Performance depends on the GPU and workload. The measured H100 attention
training cases benefited from this scheduling, but review measurements on an
RTX PRO 4500 found narrow forward 11-16% slower than the parent row kernels.
That is a forward-only observation, not an E2E result; this opt-in path does
not promise a speedup on every supported device or shape.

Requirements and limits:

- The kernels need Triton on a CUDA or ROCm GPU; otherwise replaced modules
  run eager.
- bfloat16 or float16, with the input and the weight in the same dtype. Other
  inputs run eager, including float32 weights under autocast.
- Norms wider than 32768 are not replaced. That covers the hidden size and
  head dimension of models such as Qwen3-235B-A22B (4096) and DeepSeek-V3
  (7168).
- Any leading shape. Non-contiguous inputs and weights are copied before the
  kernels run. The output and the input gradient the kernels produce are
  contiguous, whereas eager RMSNorm follows the strides of its input and of
  the incoming gradient.
- First-order gradients for the input and the weight; the epsilon is a
  constant. Differentiating those gradients again (double backward) raises.
  ``torch.compile`` and ``torch.func`` transforms are not covered.

**Fused weighted restore (experimental):**

After the combine all-to-all, AutoEP holds one row per routed assignment and has
to turn it back into one row per token. ``combine_impl`` selects how:

.. code-block:: json

    {
        "expert_parallel": {
            "enabled": true,
            "autoep_size": 16,
            "preset_model": "qwen3_moe",
            "combine_impl": "fused_weighted_sum"
        }
    }

``"auto"`` (default) resolves to ``"weighted_sum"``, which scatters the rows into
a zero-filled ``[tokens * top_k, hidden]`` buffer, widens it to FP32 to apply the
routing weights, and reduces over top-k. ``"fused_weighted_sum"`` computes the
weighted reduction in one kernel launch: each program owns a whole token and
walks the hidden dimension in chunks, multiplying each routed row by its score
in FP32 and accumulating the products in slot order in FP32. FP contraction is
disabled so each product rounds before it is added; the result is cast only
once to the output dtype. Neither the scattered buffer nor the FP32
intermediate is allocated. At the canonical shape the FP32 intermediate alone
is 64 MiB per layer.

The top-k summation order can differ from eager, so results are within the
existing numerical tolerances, not bitwise unchanged. Only the forward
reduction changes: the backward, collectives, router, grouped GEMM and
expert-major reorder are untouched.

With AutoEP+AutoTP folding (``tensor_parallel.autotp_size`` greater than 1),
each tensor-parallel peer sends only part of the routed assignments to the
experts. The restore first all-gathers the rows, their token and top-k slot,
and their routing weights over the tensor-parallel group, as the default
restore does, and then reduces the gathered rows with the same kernel. The
default folded restore multiplies and adds the rows in the activation dtype,
one top-k slot at a time; the fused restore does both in FP32.

``"fused_weighted_sum"`` is rejected, rather than quietly ignored, when it would
have nothing to replace or would change semantics:

- ``expert_tensor_parallel_size`` greater than 1;
- ``comm_backend="deepep"`` with expert parallelism, because DeepEP already
  restores and reduces its routed rows;
- a resolved ``score_apply`` other than ``"post"``;
- activations that are not bfloat16, float16, or float32, a non-CUDA device, or
  a build without Triton.

Failing fast matters for measurement: a run that asked for the fused reduction
and silently got the eager one would report the difference between an
implementation and itself.

**Fused rotary position embedding (experimental):**

RoPE belongs to the attention layers rather than to AutoEP, so it is not
configured under ``expert_parallel``. DeepSpeed provides an opt-in
installer that runs Hugging Face's ``apply_rotary_pos_emb`` with a fused Triton
kernel:

.. code-block:: python

    from deepspeed.ops.triton_ops.fused_rotary_pos_emb import replace_rotary_pos_emb

    patched = replace_rotary_pos_emb(model)

The eager function computes ``q * cos + rotate_half(q) * sin`` in several
elementwise kernels, each reading and writing the whole query or key tensor.
The fused kernel reads each tensor once and writes it once, in the forward and in
the backward, and applies each position's ``cos`` and ``sin`` to all of its
heads. Every product and sum is rounded to the input dtype where the eager
expression rounds it, so the outputs, and the gradients for the queries and
keys, equal eager's element for element as compared by ``torch.equal``, which
does not distinguish ``+0.0`` from ``-0.0``.

Attention modules look ``apply_rotary_pos_emb`` up in their modeling module, so
the installer replaces it there: the replacement applies to every model of that
architecture in the process, not only to ``model``, and
``restore_rotary_pos_emb()`` undoes it. A modeling module is patched only if one
of the model's submodules is defined in it, it is listed in
``SUPPORTED_ROTARY_MODULES`` (Llama, Mistral, Mixtral, Qwen2, Qwen2-MoE, Qwen3,
Qwen3-MoE and DeepSeek-V3), and its ``apply_rotary_pos_emb`` and
``rotate_half`` still have the code of the split-half expression: the same
bytecode, names, constants and defaults, whatever their docstrings. Other
architectures define functions of the same name that rotate only part of the
head dimension or add casts, so a module whose function has changed is left
alone with a warning. The return value is the number of modeling modules
patched: 1 for Qwen3-30B-A3B.

The replacement runs the kernel when the queries, keys, ``cos`` and ``sin`` are
bfloat16 or float16 CUDA tensors of one dtype, the head dimension is even, at
most 512 and has unit stride, and ``cos`` and ``sin`` do not require grad. For
any other input it runs the original function, so the result is exactly eager's,
and logs a warning once. ``fused_apply_rotary_pos_emb`` in the same module
applies the kernel directly and raises on unsupported inputs instead.

Requirements and limits:

- The kernel needs Triton on a CUDA or ROCm GPU; otherwise the replaced
  function runs eager.
- All four tensors must be on one device. Launches use that device's current
  stream even if another device is current, and restore the caller's current
  device afterwards.
- ``unsqueeze_dim`` 1 (heads before the sequence) or 2 (sequence before the
  heads), with ``cos`` and ``sin`` of shape ``[batch, sequence, head_dim]`` or
  ``[1, sequence, head_dim]``.
- For dense layouts, such as attention's transposed projection, outputs keep
  the strides of the queries and keys, as eager's do; other non-contiguous
  inputs can give outputs laid out differently from eager's. The gradients for
  the queries and keys take the layout of the outputs, whereas eager's follow
  the incoming gradient, so weight gradients computed from them further back,
  such as the query projection's, can differ from eager's in the last bits.
- Transformers releases whose ``apply_rotary_pos_emb`` still takes
  ``position_ids``, such as 4.51, are left unpatched.
- First-order gradients for the queries and keys; ``cos`` and ``sin`` are
  constants. Differentiating those gradients again (double backward) raises.
  ``torch.compile`` and ``torch.func`` transforms are not covered.

**Attention outputs kept for the recompute (experimental):**

Like RoPE, this belongs to the attention layers, so it is installed rather than
configured under ``expert_parallel``:

.. code-block:: python

    from deepspeed.runtime.activation_checkpointing.attention_stash import install_attention_stash

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    stashed_layers = install_attention_stash(model, num_layers=30)

With Hugging Face per-layer reentrant checkpointing, backward recomputes each
decoder layer, including its attention forward. For the last ``num_layers``
decoder layers, the first forward instead calls the cuDNN SDPA op that
``F.scaled_dot_product_attention`` dispatches to, with the log-sum-exp its
backward needs, and keeps the output until the layer's recompute. The recompute
still recomputes the projections, norms and rotary embedding, then builds the
attention node from the kept output; its backward is the call PyTorch's own
derivative makes. Each stashed layer saves one attention forward per
micro-batch and holds one attention output plus its FP32 log-sum-exp from its
forward to its recompute: ``batch * seq * heads * (head_dim * 2 + 4)`` bytes for
BF16, 136 MB per layer for Qwen3-30B-A3B at batch 4 and sequence 4096. Choose
``num_layers`` to fit that memory.

In the tested cuDNN configuration, the attention output and key/value
gradients were numerically equal under ``torch.equal`` to Hugging Face's SDPA
call; this is not a guarantee of matching signed-zero bit patterns. cuDNN accumulates the query
gradient non-deterministically, which is why PyTorch does not select cuDNN SDPA
under ``torch.use_deterministic_algorithms(True)``. The query gradient from a
kept output is as accurate as a normal recompute's against an FP32 reference,
and differs from one only as much as two normal recomputes differ from each
other.

Measured with an equivalent benchmark prototype on Qwen3-30B-A3B, 8 H100
GPUs, ``autoep_size=8`` with DeepEP, sequence 4096, micro-batch 4, 16
accumulation steps: 30 stashed layers took
528 ms (2.8%) off a 18.7 s step and raised peak allocated memory by 4.1 GB;
all 48 layers took 826 ms (4.4%) for 6.5 GB.

Each kept output belongs to one checkpoint call of its decoder layer. The stash
records the call inside the callable the layer's reentrant checkpoint runs, and
the recompute runs that same callable again, so a backward can only use the
output its own forward kept. This holds whether Transformers checkpoints the
layer's ``__call__`` or only its ``forward``, and when several live forwards
read the same input tensor, such as one ``inputs_embeds`` passed twice; their
backwards may run in any order. The output of a forward whose graph is freed
without a backward is released with that graph. A checkpoint call made without
grad, such as generation or a ``torch.no_grad()`` forward in training mode,
builds no graph and uses the normal attention.

Requirements and limits:

- A Hugging Face model with ``attn_implementation="sdpa"``, whose decoder
  layers are ``GradientCheckpointingLayer`` modules with a ``self_attn``
  submodule, trained with Hugging Face per-layer gradient checkpointing and
  ``use_reentrant=True``, enabled before installing; installation raises
  otherwise. Each stashed layer's checkpoint function becomes the same
  reentrant ``torch.utils.checkpoint`` call that also records the layer's input.
  Enabling or disabling checkpointing afterwards replaces it, and the next
  training forward or recompute of a stashed layer raises, as does a training
  forward outside such a checkpoint.
- PyTorch must select cuDNN SDPA for the layer's inputs, which needs CUDA with
  cuDNN and depends on the GPU; causal self-attention without an attention mask
  (no padding), attention dropout, a KV cache, a ``position_bias`` or a
  ``softcap``. Anything else raises when the layer runs.
- First-order query/key/value gradients only; ``create_graph=True`` raises.
  A saved output is consumed once, so repeated backward through a retained
  graph is not supported. Evaluation, including under ``torch.inference_mode()``,
  bypasses the stash.
- The installer wraps Hugging Face's ``"sdpa"`` entry in
  ``ALL_ATTENTION_FUNCTIONS`` for the whole process; attention modules without a
  stash call the original function. Installing twice on one layer raises
  before changing any other selected layer. Pending inputs are released even
  when the decoder forward raises.
- The registry entry must be the canonical Hugging Face SDPA function, or
  this installer's own wrapper around it. Existing Ulysses or custom SDPA
  wrappers are rejected before any patch is installed; bypassing their
  communication or attention semantics would be incorrect.
- ``torch.compile`` and DeepSpeed's own activation checkpointing are not
  covered.

**Constraints:**

- ``autoep_size`` must divide ``num_experts`` for all detected MoE layers.
- ``autoep_size=1`` is valid: all experts remain local (no AllToAll), useful
  for functional testing on a single GPU.
- AutoEP combines with AutoTP (``tensor_parallel.autotp_size > 1``) by
  folding: on the same ranks, AutoTP shards the layers its partition
  specification names and AutoEP distributes the routed experts. Folding
  supports ZeRO stages 0 to 3 with ``expert_tensor_parallel_size=1``. With
  ZeRO stage 3 the optimizer can be offloaded to the CPU
  (``offload_optimizer.device: "cpu"``); folding rejects optimizer offload
  with ZeRO stages 1 and 2 or to NVMe, Muon with optimizer offload, parameter
  offload, and DeepCompile. Tensor model parallelism from ``mpu`` is not
  supported.
- AutoEP with ZeRO Stage 3 is supported only without sequence parallelism,
  hpZeRO secondary tensor groups, non-1 expert tensor parallelism, or
  quantized gradients.
- Regular checkpoint save/load requires matching ``autoep_size`` and, under
  folding, matching ``tensor_parallel.autotp_size``. To change
  ``autoep_size``, ``tensor_parallel.autotp_size`` or data-parallel world size
  across runs for the same AutoEP-detected model topology, convert the
  checkpoint to Universal Checkpoint format and load it with
  ``checkpoint.load_universal``; see the
  `Universal Checkpointing tutorial </tutorials/universal-checkpointing/>`__
  for the detailed flow and constraints.
- DeepSeek-V2 and DeepSeek-V3 AutoEP do not support load-balance expert bias
  yet. The built-in DeepSeek presets disable it by default; explicit non-null
  values fail.

Gradient clipping under folding
-------------------------------

For AutoEP with AutoTP at ZeRO stages 1 and 2, the routed-expert gradient norm
sums squared partition contributions over expert data parallelism and then
expert parallelism. Every expert owner contributes, including owners whose
tensor-parallel rank is nonzero. This expert total does not receive another
tensor-parallel sum. Replicated and tensor-parallel dense parameters retain
their existing norm reductions. Native MoE groups in the same optimizer
retain their model-parallel reduction and expert-norm averaging.

The clipping coefficient in ``engine.step()`` therefore uses each logical
expert once. The sharded-attention regression checks complete gradients,
the global norm, and actual FP32 SGD updates against the unsharded reference.
Thresholds at half and twice the reference norm cover active clipping and
an unclipped control, including models built under ``deepspeed.zero.Init``
at ZeRO stage 3.

Chunked causal-LM loss
----------------------

Long sequences with large vocabularies spend much of their peak memory on the
language-model loss rather than on the model. Hugging Face's
``ForCausalLMLoss`` upcasts the full ``[tokens, vocab]`` logits to FP32 and
keeps an FP32 log-softmax for backward, and backward allocates two more FP32
tensors of the same size. At 8,192 tokens and Qwen3's 151,936-token
vocabulary each is about 5 GB, and all of them are live when backward starts,
which is where AutoEP training memory peaks.

``install_chunked_causal_lm_loss`` replaces that loss with one that computes
the same FP32 cross entropy without them: forward keeps only the logits it was
given plus one FP32 value per token, and backward recomputes the softmax and
writes the gradient directly in the logits' dtype. With ``backend="triton"``,
the default, a Triton kernel does each pass in a single read of the logits on
CUDA and ROCm GPUs. With ``backend="torch"``, or where Triton cannot run, a
PyTorch implementation does the same arithmetic in blocks of rows.
The loss, the label shifting, ``ignore_index`` and ``num_items_in_batch``
normalization follow ``ForCausalLMLoss``; gradients may differ from it by one
BF16/FP16 rounding step where the FP32 evaluation order lands on a rounding
boundary. It has no second derivative: backward with ``create_graph=True``
raises. It is opt-in, and it refuses models whose ``loss_function`` is not
the stock ``ForCausalLMLoss``:

.. code-block:: python

    from deepspeed.ops.triton_ops.chunked_cross_entropy import install_chunked_causal_lm_loss

    install_chunked_causal_lm_loss(model)
    engine, optimizer, _, _ = deepspeed.initialize(model=model, config=ds_config)

Class-index targets must have dtype ``torch.long``. Other dtypes, including
floating-point and boolean labels, are rejected instead of being converted.
When ``shift_labels`` is provided, it is the target used by the loss; unused
``labels`` are not dtype-checked. ``block_rows`` must be a positive integer
or ``None`` for automatic sizing, even when the selected backend does not use
row blocking. Invalid settings are rejected before a backend runs. A model
with a non-writable stock ``loss_function`` raises an actionable error rather
than being silently left unmodified.

Planning expert placement transfers
-----------------------------------

An ``AutoEPMoELayer`` can describe where its live expert weights are, and plan
the copies that would move them to another expert placement, for example one
with a different EP size. Planning moves no data, does not
plan optimizer states, and does not change the placement the layer runs with.

.. code-block:: python

    from deepspeed.checkpoint.autoep_affine import make_autoep_placement_descriptor

    # layer: an AutoEPMoELayer after deepspeed.initialize()
    affine_maps = layer.expert_affine_maps()  # {"w1": ParamAffineMap, "w2": ..., "w3": ...}

    # Move 8 experts onto 2 EP ranks: rank 0 holds experts 0-2, rank 1 holds experts 3-7.
    target = make_autoep_placement_descriptor(8, [[0, 1, 2], [3, 4, 5, 6, 7]])
    plans = layer.plan_expert_transfer(target)  # {"w1": TransferPlan, "w2": ..., "w3": ...}
    for segment in plans["w1"].segments:
        ...  # copy segment.shape elements from the source shard into the target shard

- ``make_autoep_placement_descriptor(num_experts, experts_by_rank)`` builds the
  target placement. ``experts_by_rank[r]`` lists the global expert IDs that
  target rank ``r`` holds, in the order they are packed in its local tensor.
  Ranks may hold different numbers of experts, non-contiguous experts, no
  experts, or experts that other ranks also hold, but every expert must be
  held by at least one rank.
- Ranks in a plan are EP-local. ``segment.source_rank`` is a rank of the
  layer's EP group; translate it with
  ``dist.get_global_rank(layer.ep_group, segment.source_rank)``.
  ``segment.target_rank`` indexes ``experts_by_rank`` of the target placement;
  mapping it to a process is up to the caller, since the target EP group may
  differ from the current one.
- ``source_offset``/``target_offset`` and the stride vectors count elements of
  a rank's packed local expert tensor ``[local_experts, ...]`` in row-major
  order. That tensor is the unpartitioned parameter: under ZeRO-3, gather the
  parameter (for example with ``deepspeed.zero.GatheredParameters``) before
  applying the offsets. Ranks are EP-local, so expert-data-parallel replicas
  are not candidates here; plan from ``expert_storage_affine_maps()`` to read
  from them.
- When several source ranks hold an element, the plan reads it from the
  lowest-ranked holder. Pass ``replica_selector``, a callable that receives a
  ``ReplicaSelectionRequest`` and returns the ``source_rank`` of one of its
  ``candidates``, to choose a different holder.
- ``limits`` takes a ``deepspeed.checkpoint.affine_transfer.PlanBudget``. A plan
  that exceeds it raises ``AffineTransferError`` instead of being truncated.
- The runtime packs experts with the contiguous, uniform placement. If the
  layer's placement descriptor describes anything else, both methods raise
  ``NotImplementedError``.

``expert_affine_maps()`` describes one packed tensor per EP rank, so ZeRO and
expert-data-parallel (EDP) storage has to be normalized before its offsets apply.
``expert_storage_affine_maps()`` instead describes what every process actually
stores, so a plan built from it reads directly from runtime storage:

.. code-block:: python

    from deepspeed.checkpoint.affine_transfer import plan_transfer

    # Built locally from the expert data parallel group table; no communication.
    storage_maps = layer.expert_storage_affine_maps()  # {"w1": ParamAffineMap, ...}
    plan = plan_transfer(target_map, storage_maps["w1"])

- Map ranks are global ranks. The logical shape is the parameter's own shape,
  and each shard is a rank's flat storage, which
  ``zero_param_storage_shard(param)`` in ``deepspeed.checkpoint.zero_affine``
  returns. Under ZeRO-0/1/2, this is ``param.detach().view(-1)``,
  which shares the parameter's storage and version counter so that
  autograd can detect in-place writes. Under ZeRO-3, it is the partition
  ``param.ds_tensor`` without its padding.
  ``target_map`` must use the same logical shape;
  ``autoep_storage_affine_map`` in ``deepspeed.checkpoint.autoep_affine`` builds
  one from a placement descriptor and its holders.
- Under ZeRO-0/1/2, every EDP replica of an EP rank stores the whole packed
  tensor and is listed as a holder. The plan reads from the lowest global rank
  unless ``replica_selector`` chooses another candidate.
- Under ZeRO-3, each EDP rank stores its partition of the packed tensor. The
  trailing padding is not part of a shard, so a rank whose partition is all
  padding, or whose EP rank holds no experts, has an empty shard and is never
  a source or target of a copy.
- The maps list only authoritative copies: the storage the optimizer step
  updates and the next forward reads, so a write through the maps lasts.
  Copies the runtime derives from them are not listed. One is the gathered
  copy ZeRO-3 keeps of a persistent parameter between forwards: it holds the
  same values after a step, but a write to it is lost once it is released, and
  a write to the shard alone is not seen while it serves the forward. For this
  reason ``zero_param_storage_shard`` refuses a gathered parameter; call
  ``engine.empty_partition_cache()`` before writing.
- The maps describe the low-precision parameters the forward reads, which is
  what a rollout engine consumes. When a training engine is the target, these
  parameters are themselves derived from its fp32 master weights, and its next
  optimizer step overwrites them; use the maps below there. Expert tensor
  parallelism (``expert_tensor_parallel_size > 1``) raises
  ``NotImplementedError``.
- ``autotp_storage_affine_maps(model)`` in ``deepspeed.checkpoint.zero_affine``
  describes the experts of an AutoEP layer with this method, so a model-wide
  description under AutoTP and AutoEP is consistent.

``expert_optimizer_storage_affine_maps()`` describes the fp32 master weights and
optimizer states the same way: map ranks are global ranks, and each shard is what
``zero_optimizer_storage_shard(param, state)`` in
``deepspeed.checkpoint.zero_affine`` returns. The master copy and every optimizer
state of a weight share one map, and a weight without them, such as a frozen one,
maps to ``None``. Under ZeRO-1/2 only the owner of a range knows it, so this call
is collective, unlike ``expert_storage_affine_maps()``: the EDP ranks exchange
their ranges, then the EP ranks exchange their maps, and every rank calls it for
the same layers in the same order. ``autotp_storage_affine_maps(model,
optimizer_states=True)`` uses it for the experts of an AutoEP layer.
NVMe-offloaded optimizer states and expert tensor parallelism raise
``NotImplementedError``. SuperOffload keeps the optimizer states in a worker
process, so there ``zero_optimizer_storage_shard`` returns only the master
weights' shard and refuses the states'.

To plan a transfer into tensor-sharded experts, split the intermediate
dimension of each expert in the target placement. For example, for a
``w1`` or ``w3`` tensor shaped ``[8, 4096, 1024]``::

    from deepspeed.checkpoint.autoep_affine import autoep_placement_to_affine_map

    target_map = autoep_placement_to_affine_map(
        target, (8, 4096, 1024), partition_dim=1, shard_widths=[2048, 2048])
    plan = plan_transfer(target_map, storage_maps["w1"])

For ``w2`` shaped ``[8, 1024, 4096]``, use axis 2. The positive widths must
sum to the size of the selected axis. Target locations are logical IDs
``ep_rank * len(shard_widths) + etp_rank``. Omitting both keywords preserves
EP-local numbering. This describes a layout for planning only. Live AutoEP
training and checkpoint loading still require expert tensor parallel size 1.

The maps and plans use the affine representation that Universal Checkpoint
uses for expert parameters; see ``deepspeed/checkpoint/affine_ir_spec.md``.
