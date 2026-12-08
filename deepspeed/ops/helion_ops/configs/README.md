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
hidden=768, fwd+bwd per MLP; harness/h2h_helion_triton.py in the project
repo, re-verified 2026-12-01 before AND after the `_dispatch.bound_call`
fast path; all fused paths bit-exact vs the for-loop on fwd/dx/dw):

| path (f+b wall)                             | pre-fix | post-fix |
|---------------------------------------------|---------|----------|
| Helion path (this package)                  | 1.76 ms | 0.59 ms  |
| `group_gemm_triton` (gate off on AMD today) | 0.69 ms | 0.66 ms  |
| native `torch._grouped_mm` (ROCm default)   | 3.2 ms  | 3.2 ms   |
| for-loop (`use_grouped_mm=False`)           | 5.2 ms  | 5.0 ms   |

Single standalone grouped-GEMM op f+b: Helion 0.171 ms vs Triton 0.216 ms
(Helion x1.27 post-fix; 0.289 vs 0.355 pre-fix). Absolute walls are
best-run figures; the robust statement from interleaved paired trials
(three independent campaigns, incl. an adversarial re-audit) is that
Helion wins EVERY paired trial at x1.12-1.25 module and x1.27-1.29 single
op. SCOPE OF THESE WALLS: the table is EAGER wall clock at total_M=768,
where both paths are CPU-bound (GPU is 0.30 ms of 2.4 ms), so it measures
dispatch cost, not kernel quality. On pure GPU time (CUDA-graph replay)
the ranking is different: `group_gemm_triton`'s kernels beat this padded
formulation at every load distribution (padding costs x1.4-1.9 of the
real GEMM work as skew grows); the opt-in ragged backend beats Triton
under skew - see the ragged section below. The x5.4 margin over native
likewise shrinks with batch: at GPU level native (whose unfused fallback
is real GEMMs) is x3.9 behind at total_M=768 but only x2.4 at 3072.
Why the Helion module was slow pre-fix: not GPU time but Helion's
per-call dispatch - its "prepared call" fast path is a single guard slot
per kernel object pinned to ONE argument-metadata combination; a miss
republishes a replacement guard via string-building + `eval()` (~0.16 ms).
An autograd MoE MLP hands each kernel object several DIFFERENT metadata
combinations per step (the shared fwd kernel serves gate/up
[M,2048]x[E,768,2048] and down-proj [M,768]x[E,2048,768]; the dx
specialization differs from fwd again), so each site's miss evicts the
spec the others need: 6 rebuilds per measured iteration, and the dw
kernel's 2 match its 2 specs exactly. `_dispatch.bound_call` caches the
compiled runner (`BoundKernel._run`, what Helion itself invokes on a slot
hit) keyed by the metadata it specializes on - unaligned tensors are
excluded from the cache outright - falling back to the official dispatch
on any mismatch; correctness never depends on the cache. The root cause
is filed upstream (ISSUE_HELION_GROUPED_GEMM.md). `group_gemm_triton`
itself runs bit-exact and fast on gfx950; it is gated off on ROCm
upstream only because it is "not verified on AMD", and this harness
verifies it.

## Ragged per-group tiling (DS_HELION_RAGGED=1, pinned-config-only)

Opt-in fwd/dx formulation (`kernels/grouped_gemm_ragged.py`): a device-side
tile table maps each real m-tile to (owner expert, row window), so the grid
scales with REAL tokens instead of E*cap padding. MI350X, CUDA-graph replay
module fwd+bwd, 10 token-count distributions, total_M in {768, 3072}
(project reports phase1/phase2): 1.10x (uniform) to 3.13x (heavy skew) vs
the padded kernels above; vs `group_gemm_triton` it wins 1.02-1.76x for
max/mean skew >= 8 and gives back ~1.2x at uniform total_M=768. Eager mode
pays ~0.1 ms extra CPU per call for table prep - hence opt-in, not default. Removes the padded formulation's
BLOCK_M | cap precondition for fwd/dx; dw is unchanged (still shares the
cap/BLOCK_N guards). Per-shape-class pinned configs below come from the
CUDA-graph sweeps in harness `c_ragged_sweep2/3.log`:

| shape class (trans_b, K, N) | block_sizes | warps | stages |
|---|---|---|---|
| fwd gate/up (True, 768, 2048) | [1, 128, 128, 64] | 8 | 2 |
| fwd down (True, 2048, 768) | [1, 64, 128, 128] | 8 | 3 |
| dx gate/up (False, 2048, 768) | [1, 64, 128, 128] | 8 | 2 |
| dx down (False, 768, 2048) | [1, 64, 128, 64] | 8 | 2 |
| anything else (default) | [1, 64, 128, 64] | 8 | 3 |
