---
title: "Low-Precision AdamW"
permalink: /tutorials/adamw-low-precision/
---

`AdamWLowPrecision` integrates packed optimizer states with DeepSpeed precision wrappers and ZeRO. The first flavor, `zipsr_a2o`, stores NF4/Dyn4 moments with FP32 block scales. State compression and master-weight removal are separate choices.

The opt-in `flavor="zero_exclusive_v4"` retains the same storage layout but rounds second moments to the nearest positive Dyn4 code instead of stochastically rounding the reciprocal denominator. Midpoint ties select the upper code. Variance scales are block maxima without a positive floor, so all-zero blocks still decode exactly to zero. The current weight update uses fresh FP32 moments before storing their compressed copies. It does not use EDEN scale calibration or change `zipsr_a2o`.

Select this flavor in `optimizer.params`, or construct `ZeroExclusiveAdamW` / `CPUZeroExclusiveAdamW` directly. Both flavors support the same master-weight modes, FP32 fallback groups, optional cautious updates and first-moment stochastic rounding. The checkpoint flavor is part of numerical identity: resuming between flavors is rejected even though storage shapes agree. Same-backend, same-topology resume is required; CPU/GPU bitwise parity is not promised.

## Configure training

Use this configuration with the usual `deepspeed.initialize`, `engine.backward`, and `engine.step` training loop:

```json
{
  "train_micro_batch_size_per_gpu": 4,
  "gradient_accumulation_steps": 2,
  "gradient_clipping": 1.0,
  "bf16": {"enabled": true},
  "data_types": {"grad_accum_dtype": "fp32"},
  "zero_optimization": {"stage": 2},
  "optimizer": {
    "type": "AdamWLowPrecision",
    "master_weights": false,
    "params": {"flavor": "zipsr_a2o", "lr": 0.001, "seed": 123}
  }
}
```

Set `master_weights=true` to retain FP32 optimizer weights while compressing moments. With `false`, BF16 stochastic writes retain small updates in expectation; gradient accumulation and clipping still use FP32. Without offload, masterless updates share the rank-owned BF16 model partition. CPU offload keeps a BF16 host partition that also stages updated weights for transfer to the GPU.

Original matrix shapes determine compression, not the shape of ZeRO's flat partition. Matrices of at least 4096 elements use one byte per element for the two packed moments plus eight bytes of scales per 128 elements. FP32 fallback moments cost eight bytes per element. Vectors, small tensors, partition-boundary fragments, and explicit `fp32_state=true` groups use that fallback. Padding does not receive weight decay.

The numerical recipe updates weights using freshly computed FP32 moments, then stores quantized moments for the next step. Second-moment rounding targets the reciprocal Adam denominator, not unbiased variance. It is not equivalent to ordinary AdamW or every optimizer bearing the ZIP-SR name.

## Direct use

```python
import torch
from deepspeed.ops.adam import ZipSRA2OAdamW

model = torch.nn.Linear(128, 128).to("cuda", dtype=torch.bfloat16)
groups = [
    {"params": [model.weight]},
    {"params": [model.bias], "weight_decay": 0.0, "fp32_state": True},
]
optimizer = ZipSRA2OAdamW(groups, lr=1e-3, seed=123)
inputs = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
loss = model(inputs).float().square().mean()
loss.backward()
optimizer.step()
optimizer.zero_grad()
```

Direct construction allocates no FP32 masters. FP32 parameters remain FP32; BF16 parameters receive stochastic writeback. `backend="reference"` selects tensor operations for debugging, including on CPU; `auto` selects Triton on CUDA. The reference path is not a performance backend.

Optional `use_cautious=true` changes the algorithm and is disabled by default. It applies blockwise normalization only to complete owned matrix blocks with a logical element count divisible by 128. Vectors and boundary fragments are exempt. `m_stochastic=true` separately enables first-moment stochastic storage.

## CPU execution

`CPUAdamWLowPrecision` is the generic CPU recipe base; `CPUZipSRA2OAdamW` is its first concrete subclass. It uses the same compressed-state layout and mathematics as `ZipSRA2OAdamW`, executing block-parallel updates in a lazy-built CPU-only C++/OpenMP extension rather than calling CUDA or decompressing full moments into persistent FP32 buffers.

For direct CPU optimization, construct `CPUZipSRA2OAdamW` with CPU parameters. Its `backend="auto"` resolves to `cpu_native`; `backend="reference"` selects the tensor oracle. FP32 and BF16 weights/gradients are accepted. To preserve FP32 gradients when updating BF16 weights, call `optimizer.set_gradient(parameter, fp32_gradient)` instead of assigning a differently typed `.grad`. Checkpoint resume requires the same resolved execution backend; CPU/GPU bitwise equivalence is not promised.

For GPU training with CPU optimizer offload, retain the existing `AdamWLowPrecision` optimizer configuration and set:

```json
"zero_optimization": {
  "stage": 2,
  "offload_optimizer": {"device": "cpu", "pin_memory": true}
}
```

DeepSpeed selects the CPU subclass automatically, just as ordinary AdamW selects CPUAdam. ZeRO stages 1 and 2 support both `master_weights` settings. Optimizer partitions and moments reside on CPU, while the model remains on GPU; gradients accumulate and clip in FP32 in both weight modes. The wrapper still copies updated partitions back to the GPU and all-gathers them. Compressed host moments alone do not imply lower GPU peaks or higher tokens/s.

Set an appropriate `OMP_NUM_THREADS` and partition physical cores among ranks; do not allow eight ranks to each use all host cores. First-touch/NUMA placement and thread affinity affect bandwidth. Cold compilation is separate from warm optimizer latency. The benchmark driver records affinity, thread counts, raw timings, state bytes and peak RSS.

## Checkpoints and supported configurations

Use the ordinary engine checkpoint APIs. Optimizer checkpoints retain byte codes, FP32 scales and fallback moments, the seed, step, recipe identity, and logical layout. Resume requires the same backend, master mode, dtype, logical ordering, and partition topology. Changing the initial seed at reconstruction does not change resumed streams: the checkpoint seed is restored.

The current `zipsr_a2o` checkpoint schema is 2. Each independently keyed Philox-4x32-7 operation stream uses all four output words, mapping logical element `i` to counter `i // 4` and word `i % 4`. This avoids discarding three outputs without reducing rounds or coupling rounding operations. Experimental schema-1 checkpoints used a different sequence and are rejected explicitly; they cannot be continued bitwise with schema 2. Same-schema, same-topology resume is covered by the optimizer and engine checkpoint tests.

The integration supports dense data parallelism at stages 0/1/2 without offload and stages 1/2 with CPU optimizer offload, with FP32 weights or BF16 weights and FP32 gradient accumulation. ZeRO-3, NVMe optimizer offload, model/expert/pipeline parallelism, elastic optimizer resume, legacy low-precision master/state flags, Reflow, ZenFlow, DeepCompile, hybrid execution and SuperOffload are not supported.
