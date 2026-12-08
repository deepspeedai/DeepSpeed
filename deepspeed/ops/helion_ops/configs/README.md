# Helion pinned configs

Production runs with `autotune_effort="none"` + a pinned `helion.Config`
selected by `(arch, kernel, shape-bucket)`. The table lives in
`deepspeed/ops/helion_ops/_configs.py` as plain dicts (diff-friendly);
`helion.Config.save()` JSON from the tuning harness can be dropped in later
as `configs/<arch>/<kernel>-<bucket>.json` if the table outgrows Python.

Why pinned (Phase-0, MI350X):
- the runtime autotuner picked configs 1.4-1.9x off the verified best;
- on affected Triton/ROCm builds some `num_stages` values silently return
  wrong results, so tuning must never be the correctness gate.

## Regenerating

```bash
DS_HELION_AUTOTUNE=1 pytest tests/unit/v1/ops/helion_ops --benchmark  # TODO: helion_tune.py (Phase 1.4)
```

Rules (from SPIKE_RESULTS.md):
1. Verify the GPU is idle (`rocm-smi --showuse`) before timing - neighbor
   contention inflated one sweep by 4x.
2. Every candidate config must pass a numerical check (fp32 reference, and
   `nan` counts as FAIL - `nan > x == False` in Python) before it can win.
3. Grouped-GEMM configs must satisfy: `BLOCK_M | cap`, `dw BLOCK_N | N`
   (enforced at runtime by the wrapper, but don't tune into invalid ones).
4. Pin `num_stages=1` for any kernel whose generated code has nested dynamic
   `tl.range` loops on gfx942/gfx950 until triton-lang/triton#<pipeliner>
   lands. The checked-in grouped-GEMM fwd `num_stages=3` is safe only
   because its single-k-loop lowering was verified numerically.

Measured performance (MI350X/gfx950, idle GPU, eager bf16, E=16 dim=2048
hidden=768 total_M=768, fwd+bwd per MLP; harness/h2h_helion_triton.py in
the project repo, re-verified 2026-12-01). These are EAGER wall clocks at
a CPU-bound small shape: on pure GPU time (CUDA-graph replay) Triton's
kernels beat this padded formulation at every load distribution - padding
costs 1.4-1.9x of the real GEMM work as skew grows - and the margin over
native measured here (x5.4) is x3.9 at GPU level at total_M=768, shrinking
to x2.4 at total_M=3072.

| path                                       | wall f+b  | vs for-loop |
|--------------------------------------------|-----------|-------------|
| `group_gemm_triton` (gate off on AMD today)| 0.69 ms   | x7.5        |
| Helion path (this package)                 | 1.76 ms   | x3.0        |
| native `torch._grouped_mm` (ROCm default)  | 3.2 ms    | x1.6        |
| for-loop (`use_grouped_mm=False`)          | 5.2 ms    | x1.0        |

All three fused paths are bit-exact vs the for-loop on fwd/dx/dw. Single
standalone grouped-GEMM op: Helion 0.289 ms vs Triton 0.355 ms (Helion
x1.23) - the module-level loss is NOT GPU time (GPU is 0.30 ms of 2.4 ms;
both paths are CPU-bound at this size) but the Helion runtime's per-call
CPU cost (~290 us fwd / ~410 us bwd per autograd call vs ~60-100 us for
the Triton wrapper). Consequence: Helion grouped GEMM is the right
fallback where no fused path is enabled, not a faster replacement for
`group_gemm_triton` - which itself is gated off on ROCm upstream only
because it is "not verified on AMD", and this harness verifies it.
