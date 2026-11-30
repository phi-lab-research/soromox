# Production recursive GVS dynamics

GVS uses forward spatial-motion propagation and backward composite-wrench
projection in both JAX and Warp. Physical joints and Magnus cells share the
same recurrence; cells on a rod share generalized coordinates. Public inertia,
gravity, Coriolis and forward-dynamics queries use this assembly; inverse
dynamics uses a value-only sweep. Fixed/floating bases, full sectional and tip
inertias, heterogeneous systems, batching, packed Warp worlds and fused actuation
are supported. Warp differentiation continues to select JAX.

Warp keeps spatial columns in registers, skips structural zeros, and projects
one mass-matrix triangle before mirroring it. Homogeneous batches of at most
64 worlds give the two force columns their own warp when the existing block
has at least `D + 32` lanes. At least 1024 worlds and 128 DOFs select separate
mass/force kernels, grouping each force column across worlds. Other launches
retain the regular layout. Default block sizes and explicit overrides are
unchanged. These thresholds were measured on the RTX 5090; they are not claimed
optimal for every GPU.

JAX forms node inertia actions inside its forward scan to avoid separate motion
histories. Public GVS forward dynamics uses a symmetrized Cholesky solve on both
CPU and GPU. Native Warp clients migrating from the old quadrature assembly
must allocate through `chain_outputs()` and recapture graphs; see the
[allocation contract](../api/execution/warp/gvs.md#recursive-dynamics-workspaces).

The [Warp experiment log](gvs-warp-optimization-round2.md) records seven measured
candidates, their accept/reject decisions, raw samples and reproducible patches.
The tables below compare only the current recursive implementation with
`origin/main`. Historical reports remain available in Git.

## Comparison method

All comparisons use public forward dynamics, including passive forces and the
dense solve, with an explicit backend and FP64. Each pair has two fresh workers;
both compile and warm before individual synchronized samples alternate, with
order reversed on each repeat. Compilation is excluded. Compiled loops change
configuration and velocity each evaluation, and GPU environments have distinct
states. There are three warmups and nine samples, with 100 evaluations per CPU
sample and 30 per GPU sample. Times are medians per complete call (whole batch
on GPU). CPU differentiation includes the primal and one normalized JVP or VJP.

Hardware: Intel Core Ultra 9 285K (CPU workers share pinned core 0), NVIDIA RTX
5090. Python 3.12.13, JAX/JAXlib 0.11.0, Warp 1.17.0. GPU timings run without
other compute jobs. Models use six strain components: 24/54/96/288/576 DOFs
represent 1/3/8/16/32 fixed-base links; 136 DOFs mixes joints and basis families.
The 198-DOF case has a floating base, degree-seven strain bases and full tip
inertia. Correctness tests also cover full sectional inertia.

The new GPU reference is an exact archive of `origin/main` at
`d82e0814cb0e1c5887499248876092df82039319`. CPU rows reuse the prior paired run:
its reference `c53d4aea` has identical production source to that main revision
(the only added source file is an unused prototype). JAX production source and
configuration hashes still match the measured recursive CPU implementation.
CPU timings were not rerun for this Warp-only change.

Raw JSON records source hashes, samples, validation and memory. `current` labels
the reference tree and `recursive` labels the PR source. The revision field is
the checkout HEAD at launch; source hashes identify the exact measured files.

Memory scopes:

- **Executable buffers:** XLA arguments + outputs + temporaries − aliases,
  including Warp scratch; excludes constants, code, contexts and libraries.
- **Host peak RSS:** whole-worker high-water mark including setup and compilation.
- **GPU allocator peak:** JAX peak bytes in use, including setup and compilation;
  excludes allocations outside JAX.
- **GPU process reservation:** per-worker `nvidia-smi` snapshot after execution,
  recorded in JSON. This is not physical peak GPU memory.

## JAX CPU: origin/main → current recursive

| DOFs | Workload | Time (µs), main → recursive | Speedup | Executable buffers (MiB) | Host peak RSS (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 54 | Forward | 101.5 → 67.0 | 1.51× | 0.17 → 0.22 | 1476 → 1365 |
| 54 | Primal + JVP | 320.5 → 215.1 | 1.49× | 0.35 → 0.46 | 1716 → 1488 |
| 54 | Primal + VJP | 466.0 → 274.3 | 1.70× | 1.10 → 0.67 | 2034 → 1626 |
| 96 | Forward | 236.9 → 148.6 | 1.59× | 0.32 → 0.60 | 1630 → 1520 |
| 96 | Primal + JVP | 754.9 → 522.2 | 1.45× | 0.72 → 1.24 | 1875 → 1646 |
| 96 | Primal + VJP | 1049.0 → 622.8 | 1.68× | 2.98 → 1.82 | 2201 → 1807 |
| 136 | Forward | 391.5 → 279.2 | 1.40× | 0.69 → 1.06 | 1811 → 1755 |
| 136 | Primal + JVP | 1294.2 → 1003.5 | 1.29× | 1.52 → 2.15 | 2048 → 1964 |
| 136 | Primal + VJP | 1846.6 → 1206.4 | 1.53× | 6.01 → 3.51 | 2316 → 2173 |
| 288 | Forward | 2037.4 → 1115.4 | 1.83× | 2.11 → 3.95 | 1906 → 1817 |
| 288 | Primal + JVP | 7441.3 → 4514.1 | 1.65× | 4.75 → 7.94 | 2137 → 1933 |
| 288 | Primal + VJP | 9648.5 → 5390.2 | 1.79× | 21.01 → 12.49 | 2433 → 2127 |
| 576 | Forward | 15047.6 → 5327.1 | 2.82× | 7.45 → 14.66 | 2481 → 2463 |
| 576 | Primal + JVP (tolerance missed) | 50631.9 → 23700.9 | 2.14× | 17.09 → 29.39 | 2619 → 2519 |
| 576 | Primal + VJP (tolerance missed) | 61053.9 → 31772.5 | 1.92× | 80.17 → 46.93 | 2950 → 2633 |

## Warp GPU: origin/main → current recursive

Values above 1× are speedups; values below 1× are regressions.

| DOFs | Batch | Time (ms/batch), main → recursive | Speedup | Executable buffers (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 1 | 0.251 → 0.315 | 0.80× | 0.03 → 0.04 |
| 24 | 64 | 0.293 → 0.334 | 0.88× | 1.37 → 2.08 |
| 24 | 256 | 0.301 → 0.358 | 0.84× | 5.49 → 8.33 |
| 24 | 1024 | 0.493 → 0.528 | 0.93× | 21.94 → 33.33 |
| 54 | 1 | 0.441 → 0.544 | 0.81× | 0.07 → 0.14 |
| 54 | 64 | 0.564 → 0.685 | 0.82× | 4.36 → 8.87 |
| 54 | 256 | 0.639 → 0.742 | 0.86× | 17.44 → 35.47 |
| 54 | 1024 | 1.712 → 1.554 | 1.10× | 69.75 → 141.89 |
| 96 | 1 | 0.874 → 0.840 | 1.04× | 0.17 → 0.43 |
| 96 | 64 | 1.161 → 1.034 | 1.12× | 10.85 → 27.09 |
| 96 | 256 | 1.544 → 1.283 | 1.20× | 43.38 → 108.35 |
| 96 | 1024 | 5.231 → 3.412 | 1.53× | 173.53 → 433.41 |
| 136 | 1 | 1.577 → 1.552 | 1.02× | 0.31 → 0.73 |
| 136 | 64 | 2.177 → 1.826 | 1.19× | 19.63 → 46.51 |
| 136 | 256 | 3.029 → 2.552 | 1.19× | 78.52 → 186.03 |
| 136 | 1024 | 11.255 → 7.701 | 1.46× | 314.10 → 744.13 |
| 198 | 1 | 2.574 → 4.339 | 0.59× | 0.61 → 1.02 |
| 198 | 64 | 4.165 → 4.932 | 0.84× | 38.96 → 64.91 |
| 198 | 256 | 7.111 → 9.491 | 0.75× | 155.85 → 259.62 |
| 198 | 1024 | 25.917 → 29.568 | 0.88× | 623.41 → 1038.49 |
| 288 | 1 | 8.626 → 2.888 | 2.99× | 1.28 → 2.97 |
| 288 | 64 | 12.273 → 3.974 | 3.09× | 81.85 → 189.82 |
| 288 | 256 | 22.723 → 8.451 | 2.69× | 327.38 → 759.26 |
| 288 | 1024 | 95.212 → 24.262 | 3.92× | 1311.75 → 3037.03 |

Remaining wall-time regressions against `origin/main`: 24 DOFs: **7.1–25.6% longer** at batches 1, 64, 256, 1024; 54 DOFs: **16.1–23.3% longer** at batches 1, 64, 256; 198 DOFs: **14.1–68.6% longer** at batches 1, 64, 256, 1024.

The recursive history still uses more memory than the original formulation.
At batch 1024:

| DOFs | Executable buffers (MiB), main → recursive | JAX GPU allocator peak (MiB), main → recursive |
| ---: | ---: | ---: |
| 24 | 21.9 → 33.3 | 129.7 → 129.7 |
| 54 | 69.8 → 141.9 | 134.1 → 262.1 |
| 96 | 173.5 → 433.4 | 277.9 → 523.1 |
| 136 | 314.1 → 744.1 | 667.1 → 761.7 |
| 198 | 623.4 → 1038.5 | 950.1 → 1062.8 |
| 288 | 1311.8 → 3037.0 | 1983.7 → 3077.1 |

## Validation and limits

- 24/24 fresh Warp GPU comparisons against `origin/main` pass, checking each
  environment at two states (relative L2 1e-7 or absolute RMS 1e-10).
- 48 Warp GPU tests and three native Warp CPU checks pass. Coverage includes
  layout branches at batches 64/65 and split kernels at batch 1024, explicit
  32-lane striding, floating bases, full/tip inertias, packed/mixed worlds and
  fused actuation.
- The prior JAX CPU comparison remains 13/15 passing. At 576 DOFs, JVP relative
  error is 1.518e-7 and VJP error is 1.123e-6, exceeding the unchanged 1e-7
  tolerance. These rows remain flagged.
- That system has condition number about 1.86e11. The recorded
  diagnostic finds coefficient/directional-coefficient agreement within 1.5e-15
  and small scaled solve residuals for both implementations. This supports
  roundoff amplification; it is not a high-precision ground truth.
- The prior 12 recursive JAX tests and 32 configuration checks remain applicable
  to unchanged source. Ruff and whitespace checks pass for this change.

## Raw data and reproduction

- [JAX CPU timing and memory](benchmarks/gvs_optimized_cpu.json)
- [Conditioning diagnostic](benchmarks/gvs_optimized_conditioning.json)
- [Warp GPU batch 1](benchmarks/gvs_warp_round2_gpu_b1.json)
- [Warp GPU batch 64](benchmarks/gvs_warp_round2_gpu_b64.json)
- [Warp GPU batch 256](benchmarks/gvs_warp_round2_gpu_b256.json)
- [Warp GPU batch 1024](benchmarks/gvs_warp_round2_gpu_b1024.json)

```bash
mkdir -p /tmp/soromox-main
git archive d82e0814 | tar -x -C /tmp/soromox-main
PYTHONPATH=src JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.40 python tools/benchmarks/benchmark_gvs_production.py \
  --baseline-root /tmp/soromox-main --device gpu --backend warp --paired \
  --batch 1024 --cases order3 three_links eight_links mixed wide_full long16 \
  --operations forward --modes primal --iterations 30 --repeats 9 \
  --output /tmp/warp-main-b1024.json
```

Repeat with batches 1, 64 and 256. CPU uses `--device cpu --backend jax --batch 1
--cases three_links eight_links mixed long16 long32 --modes primal jvp vjp
--iterations 100 --repeats 9 --paired`.
