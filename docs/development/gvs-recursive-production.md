# Production recursive GVS dynamics

GVS uses forward spatial-motion propagation and backward composite-wrench
projection in both JAX and Warp. Physical joints and Magnus cells share the
same recurrence; cells on a rod share generalized coordinates. Public inertia,
gravity, Coriolis and forward-dynamics queries use this assembly; inverse
dynamics uses a value-only sweep. Fixed/floating bases, full sectional and tip
inertias, heterogeneous systems, batching, packed Warp worlds and fused actuation
are supported. Warp differentiation continues to select JAX.

Warp keeps spatial columns in registers and skips structural zeros. Homogeneous
CUDA launches reuse node scratch to save composite wrenches and project them
in a separate kernel with one thread per output entry. Each thread sums the
contributions for its coordinate before writing the result, eliminating
per-cell updates to the output matrix. One mass-matrix triangle is written and
mirrored without atomics. This removes the serial loop over local coordinates
from the spatial sweep, especially benefiting wide strain bases. Packed and
direct native kernels retain projection inside the sweep. Small homogeneous
batches use spare lanes to separate mass and force branches. Spatial block-size
overrides remain supported; projection uses 128-thread blocks.

JAX forms node inertia actions inside its forward scan to avoid separate motion
histories. GVS solves symmetrized mass systems with Cholesky on CPU and GPU.
Native Warp
clients migrating from the original quadrature assembly must allocate through
`chain_outputs()` and recapture graphs; see the
[allocation contract](../api/execution/warp/gvs.md#recursive-dynamics-workspaces).
The latest projection change requires no additional scratch allocations.

The [Warp experiment log](gvs-warp-optimization-round3.md) records the profiles,
measured candidates, accept/reject decisions, raw samples and patches.
The tables below compare only the current recursive implementation with
`origin/main`. Historical experiments remain available separately.

## Comparison method

All comparisons use public forward dynamics, including passive forces and the
dense solve, with an explicit backend and FP64. Each pair has two fresh workers;
both compile and warm before individual synchronized samples alternate, with
order reversed on each repeat. Compilation is excluded. Compiled loops change
configuration and velocity each evaluation, and GPU environments have distinct
states. There are three warmups and nine samples, with 100 evaluations per CPU
sample and 30 per GPU sample. Times are medians per complete call (whole batch
on GPU). CPU differentiation includes the primal and one normalized state JVP or VJP.
GPU pairs check for unrelated compute processes before and after timing and
reject the pair if any are present.

Hardware: Intel Core Ultra 9 285K (CPU workers share pinned core 0), NVIDIA RTX
5090. Python 3.12.13, JAX/JAXlib 0.11.0, Warp 1.17.0. GPU timings run without
other GPU compute jobs. Models use six strain components: 6/24/54/96/288/576 DOFs
represent 1/1/3/8/16/32 fixed-base links; 136 DOFs mixes joints and basis families.
The 198-DOF case has a floating base, four links, degree-seven strain bases and
full tip inertia. Correctness tests also cover full sectional inertia.

The fresh GPU reference is an exact archive of `origin/main` at
`d82e0814cb0e1c5887499248876092df82039319`. CPU rows retain the prior interleaved
run: its reference `c53d4aea` has identical production source to that main
revision (the only added source file is an unused prototype). CPU assembly,
configuration and Cholesky calculations are unchanged, with matching source
hashes. CPU timings were not rerun for this Warp optimization; the recursive
JAX tests were rerun.

Raw JSON records source hashes, samples, validation and memory. `current` labels
the reference tree and `recursive` labels the PR source. The revision field is
the checkout HEAD at launch; source hashes identify the exact measured files.

## What the memory columns measure

**Planned array memory** means the compiler's allocation plan for one compiled
forward-dynamics call: input arrays + output arrays + temporary/workspace arrays
− aliased storage. It includes Warp scratch buffers. The tables show absolute
sizes in **MiB (2²⁰ bytes), `origin/main → recursive`**, not memory ratios.
This is neither executable-file size nor measured runtime peak RAM/VRAM. It
excludes compiled code, constants, device contexts and library allocations.

**Host peak RSS** is the whole-worker high-water mark, including model setup and
compilation. **JAX GPU allocator peak** is peak live memory inside JAX's allocator,
also including setup and compilation; it excludes allocations outside JAX.
The per-worker `nvidia-smi` reservation in the raw JSON is a snapshot after
execution, not a measured physical GPU-memory peak. These scopes are different
and should not be compared as interchangeable totals.

## JAX CPU: origin/main → current recursive

| DOFs | Workload | Time (µs), main → recursive | Speedup | Planned array memory (MiB), main → recursive | Host peak RSS (MiB), main → recursive |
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

Values above 1× are speedups; values below 1× are regressions. These are measured
medians; differences of a few percent are near parity.

| DOFs | Batch | Time (ms/batch), main → recursive | Speedup | Planned array memory (MiB), main → recursive |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 1 | 0.146 → 0.198 | 0.74× | 0.01 → 0.01 |
| 6 | 64 | 0.144 → 0.148 | 0.98× | 0.41 → 0.59 |
| 6 | 256 | 0.146 → 0.158 | 0.92× | 1.63 → 2.37 |
| 6 | 1024 | 0.230 → 0.216 | 1.07× | 6.52 → 9.47 |
| 24 | 1 | 0.249 → 0.266 | 0.94× | 0.03 → 0.04 |
| 24 | 64 | 0.303 → 0.294 | 1.03× | 1.37 → 2.08 |
| 24 | 256 | 0.315 → 0.313 | 1.01× | 5.49 → 8.33 |
| 24 | 1024 | 0.490 → 0.495 | 0.99× | 21.94 → 33.33 |
| 54 | 1 | 0.448 → 0.378 | 1.19× | 0.07 → 0.14 |
| 54 | 64 | 0.564 → 0.522 | 1.08× | 4.36 → 8.87 |
| 54 | 256 | 0.635 → 0.592 | 1.07× | 17.44 → 35.47 |
| 54 | 1024 | 1.713 → 1.403 | 1.22× | 69.75 → 141.89 |
| 96 | 1 | 0.874 → 0.646 | 1.35× | 0.17 → 0.43 |
| 96 | 64 | 1.163 → 0.853 | 1.36× | 10.85 → 27.09 |
| 96 | 256 | 1.542 → 1.156 | 1.33× | 43.38 → 108.35 |
| 96 | 1024 | 5.300 → 3.112 | 1.70× | 173.53 → 433.41 |
| 136 | 1 | 1.570 → 1.009 | 1.56× | 0.31 → 0.73 |
| 136 | 64 | 2.187 → 1.341 | 1.63× | 19.63 → 46.51 |
| 136 | 256 | 3.022 → 2.069 | 1.46× | 78.52 → 186.03 |
| 136 | 1024 | 11.244 → 6.976 | 1.61× | 314.10 → 744.13 |
| 198 | 1 | 2.568 → 1.348 | 1.91× | 0.61 → 1.02 |
| 198 | 64 | 4.158 → 2.100 | 1.98× | 38.96 → 64.91 |
| 198 | 256 | 7.155 → 4.368 | 1.64× | 155.85 → 259.62 |
| 198 | 1024 | 25.909 → 14.602 | 1.77× | 623.41 → 1038.49 |
| 288 | 1 | 8.646 → 1.966 | 4.40× | 1.28 → 2.97 |
| 288 | 64 | 12.266 → 3.220 | 3.81× | 81.85 → 189.82 |
| 288 | 256 | 22.640 → 7.166 | 3.16× | 327.38 → 759.26 |
| 288 | 1024 | 95.176 → 24.662 | 3.86× | 1311.75 → 3037.03 |

Remaining wall-time regressions against `origin/main`: 6 DOFs: **2.5–36.0% longer** at batches 1, 64, 256; 24 DOFs: **1.1–6.8% longer** at batches 1, 1024.

The recursive node history still uses more GPU array memory than the original
formulation. At batch 1024:

| DOFs | Planned array memory (MiB), main → recursive | JAX GPU allocator peak (MiB), main → recursive |
| ---: | ---: | ---: |
| 6 | 6.5 → 9.5 | 128.4 → 128.4 |
| 24 | 21.9 → 33.3 | 129.7 → 129.7 |
| 54 | 69.8 → 141.9 | 134.1 → 262.1 |
| 96 | 173.5 → 433.4 | 277.9 → 523.1 |
| 136 | 314.1 → 744.1 | 667.1 → 761.7 |
| 198 | 623.4 → 1038.5 | 950.1 → 1063.1 |
| 288 | 1311.8 → 3037.0 | 1983.8 → 3077.0 |

## Validation and limits

- 28/28 fresh Warp GPU comparisons against `origin/main` pass, checking each
  environment at two states (relative L2 1e-7 or absolute RMS 1e-10).
- 53 Warp/CUDA checks pass, including projection across block strides and large
  batches, rigid links with zero active strain coordinates, floating/full models,
  packed/mixed worlds, fused actuation, and solve JVP/VJP/nested batching.
- Three native Warp CPU checks and all 15 recursive JAX CPU tests pass.
- The retained CPU comparison remains 13/15 passing. At 576 DOFs, JVP relative
  error is 1.518e-7 and VJP error is 1.123e-6, exceeding the unchanged 1e-7
  tolerance. These rows remain flagged.
- That system has condition number about 1.86e11. The recorded diagnostic finds
  coefficient/directional-coefficient agreement within 1.5e-15 and small scaled
  solve residuals for both implementations. This supports roundoff amplification;
  it is not a high-precision ground truth.
- Prior configuration checks cover unchanged configuration source. Ruff and
  whitespace checks pass for this change. The existing small-batch force
  layout was measured on an RTX 5090 and is not claimed optimal for every GPU.

## Raw data and reproduction

- [Retained JAX CPU timing and memory](benchmarks/gvs_optimized_cpu.json)
- [Conditioning diagnostic](benchmarks/gvs_optimized_conditioning.json)
- [Warp GPU batch 1](benchmarks/gvs_warp_round3_gpu_b1.json)
- [Warp GPU batch 64](benchmarks/gvs_warp_round3_gpu_b64.json)
- [Warp GPU batch 256](benchmarks/gvs_warp_round3_gpu_b256.json)
- [Warp GPU batch 1024](benchmarks/gvs_warp_round3_gpu_b1024.json)

```bash
mkdir -p /tmp/soromox-main
git archive d82e0814 | tar -x -C /tmp/soromox-main
PYTHONPATH=src JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.40 python tools/benchmarks/benchmark_gvs_production.py \
  --baseline-root /tmp/soromox-main --device gpu --backend warp --paired \
  --batch 1024 --cases constant order3 three_links eight_links mixed wide_full long16 \
  --operations forward --modes primal --iterations 30 --repeats 9 \
  --output /tmp/warp-main-b1024.json
```

Repeat with batches 1, 64 and 256. CPU uses `--device cpu --backend jax --batch 1
--cases three_links eight_links mixed long16 long32 --modes primal jvp vjp
--iterations 100 --repeats 9 --paired`.
