# Production recursive GVS dynamics

GVS uses recursive virtual-joint dynamics in JAX and Warp. Motion propagates
forward through the physical joints and Magnus cells. Quadrature inertia actions
and velocity/gravity wrenches propagate backward and project onto local
coordinates. Cells of the same rod share coordinates. Public inertia, gravity,
Coriolis and forward-dynamics queries use this assembly; inverse dynamics uses
a value-only sweep. Fixed and floating bases, full sectional and tip inertias,
heterogeneous bases/joints, batching, packed Warp worlds and fused actuation are
supported. Warp derivatives continue to select JAX.

## Follow-up optimization

Nsight Systems profiling of the initial recursive implementation at 96 DOFs and
batch 64 attributed 60.3% of GPU kernel time to the chain sweep: **818.7 µs per
call**. CUDA graph nodes were explicitly traced after warming the compiled
changing-state loop. This identified the assembly kernel as the largest cost;
the dense LU solve was the next major cost. The same warmed profile after
optimization measures **493.7 µs** for the chain sweep: **1.66× faster**, or
39.7% less kernel time. This is a kernel measurement, separate from the complete
forward-dynamics timings below.

The optimized Warp sweep assigns a complete spatial column to each lane. Motion
and backward composite vectors remain in registers, removing all per-node block
barriers and scratch-buffer exchanges. It skips fixed identity joints, the final
massless tip, inactive mass columns and the zero blocks of SE(3) adjoints. It
projects one triangle of the symmetric mass matrix and mirrors each entry with
one owning thread. Structural dimensions remain runtime inputs; this is the same
implementation used by homogeneous, packed, floating and fused kernels.

Default block sizes round the mass and two force columns up in multiples of 64,
with a 320-thread cap. Explicit `GVSBackendParams(warp_block_dim=...)` overrides
remain supported. The tuning sweep showed a tradeoff: smaller blocks can improve
large-batch throughput, while enough threads to handle each column in one pass
reduce single-system latency. The default is a compromise, not a claim that one
block size is optimal for every device and batch.

JAX now forms each node's inertia actions inside its forward scan. The reverse
scan consumes these directly, eliminating separate stored Jacobian, velocity,
bias and gravity histories. Experiments with dense subspaces, packing the scan
carry and scan unrolling did not give consistent benefits and were not retained.
Public GVS forward dynamics now uses a symmetrized Cholesky solve on GPU as well
as CPU, exploiting the positive-definite mass matrix.

Native Warp allocations retain the node-history contract introduced by this PR.
Some reserved workspace fields are now unused, but signatures and shapes remain
compatible with the initial recursive version. Clients migrating from the old
quadrature implementation must allocate through `chain_outputs()` and recapture
graphs; see the [allocation contract](../api/execution/warp/gvs.md#recursive-dynamics-workspaces).

## Comparison method

The original production reference is `c53d4aea`; its GVS assembly is identical
to `origin/main` at `d82e0814`. The initial recursive reference is `09fa70fc`.
Both references are immutable extracted source trees. The benchmark calls the
public production forward-dynamics API, including the dense solve and passive
forces, with an explicit backend. `current` in each JSON means that file's
reference tree; `recursive` means the optimized tree. Raw files record source
hashes, individual timing samples, numerical comparisons and memory measurements.
Source hashes identify the measured content; the `revision` field records the
checkout HEAD at launch, which can precede the commit containing those edits.

All final comparisons keep two fresh workers alive, compile and warm both,
then alternate synchronized timing samples, reversing execution order every
repeat. The CPU workers share one pinned core; only one is timed at a time.
GPU workers coexist in memory, but their timed workloads execute alternately.
Compilation is excluded. Each compiled loop changes configuration and velocity;
GPU batches also contain distinct states. There are three warmups and nine
samples, with 100 evaluations per CPU sample and 30 per GPU sample. Tables show
medians per complete call (the whole batch on GPU). CPU differentiation includes
the primal plus one normalized JVP or VJP, not a full Jacobian.

Hardware: Intel Core Ultra 9 285K, CPU core 0; NVIDIA RTX 5090. Runtime:
Python 3.12.13, JAX/JAXlib 0.11.0, Warp 1.17.0, FP64. The GPU was available with
only small background allocations for this sweep. Unrelated processes were not
stopped. Earlier measurements under heavier shared GPU load are preserved in the
[initial report](gvs-recursive-production-initial.md); compare the paired results
below rather than dividing numbers from different sessions.

The timing models use six strain components. 24/54/96/288/576 DOFs correspond to
1/3/8/16/32 fixed-base links; 136 DOFs mixes physical joints and strain bases.
Floating bases, full inertias and fused actuation are covered by correctness tests.

Memory scopes are distinct:

- **Executable buffers:** XLA arguments + outputs + temporaries − aliases for
  the compiled scalar/public call, including Warp scratch allocations. This is
  the allocation plan, excluding constants, code, contexts and library memory.
- **Host peak RSS:** whole-process high-water mark, including setup, compilation,
  validation and execution; it is not execution-only memory.
- **GPU allocator peak:** JAX peak bytes in use across the fresh worker, including
  setup and compilation. It excludes allocations outside JAX.
- **GPU process reservation:** the worker's `nvidia-smi` snapshot after execution,
  recorded in JSON. This is not a measurement of physical peak GPU memory.

## JAX CPU: original → optimized

| DOFs | Workload | Time (µs) | Speedup | Executable buffers (MiB) | Host peak RSS (MiB) |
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

Relative to the initial recursive executable, the forward-scan fusion reduces 288-DOF primal buffers from **5.23 to 3.95 MiB** and primal-plus-JVP buffers from **10.44 to 7.94 MiB** (about 24% less in each case). Reverse-mode buffers are approximately unchanged (12.48 → 12.49 MiB). The initial allocation plans are recorded in [the original CPU data](benchmarks/gvs_production_cpu.json).

## Warp GPU: original → optimized

Values above 1× are speedups; values below 1× are regressions. Whole-batch times
are milliseconds. Memory is the compiled public forward-dynamics allocation plan.

| DOFs | Batch | Time (ms/batch) | Speedup | Executable buffers (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 1 | 0.253 → 0.343 | 0.74× | 0.03 → 0.04 |
| 24 | 64 | 0.296 → 0.364 | 0.81× | 1.37 → 2.08 |
| 24 | 256 | 0.310 → 0.365 | 0.85× | 5.49 → 8.33 |
| 24 | 1024 | 0.494 → 0.537 | 0.92× | 21.94 → 33.33 |
| 54 | 1 | 0.454 → 0.547 | 0.83× | 0.07 → 0.14 |
| 54 | 64 | 0.569 → 0.687 | 0.83× | 4.36 → 8.87 |
| 54 | 256 | 0.637 → 0.741 | 0.86× | 17.44 → 35.47 |
| 54 | 1024 | 1.713 → 1.549 | 1.11× | 69.75 → 141.89 |
| 96 | 1 | 0.882 → 0.832 | 1.06× | 0.17 → 0.43 |
| 96 | 64 | 1.163 → 1.032 | 1.13× | 10.85 → 27.09 |
| 96 | 256 | 1.543 → 1.286 | 1.20× | 43.38 → 108.35 |
| 96 | 1024 | 5.222 → 3.408 | 1.53× | 173.53 → 433.41 |
| 136 | 1 | 1.574 → 1.637 | 0.96× | 0.31 → 0.73 |
| 136 | 64 | 2.193 → 1.918 | 1.14× | 19.63 → 46.51 |
| 136 | 256 | 3.020 → 2.555 | 1.18× | 78.52 → 186.03 |
| 136 | 1024 | 11.245 → 8.971 | 1.25× | 314.10 → 744.13 |
| 288 | 1 | 8.633 → 2.892 | 2.99× | 1.28 → 2.97 |
| 288 | 64 | 12.271 → 3.991 | 3.07× | 81.85 → 189.82 |
| 288 | 256 | 22.694 → 8.445 | 2.69× | 327.38 → 759.26 |
| 288 | 1024 | 95.143 → 28.561 | 3.33× | 1311.75 → 3037.03 |

Remaining wall-time regressions: 24 DOFs: **8.6–35.9% longer** at batch sizes 1, 64, 256, 1024; 54 DOFs: **16.4–20.6% longer** at batch sizes 1, 64, 256; 136 DOFs: **4.0% longer** at batch sizes 1.

The recursive history still costs more memory than the original implementation.
At batch 1024, the allocator peaks (which include compilation/setup) are:

| DOFs | JAX GPU allocator peak (MiB), original → optimized |
| ---: | ---: |
| 24 | 129.7 → 129.7 |
| 54 | 134.1 → 262.1 |
| 96 | 277.9 → 523.1 |
| 136 | 667.1 → 761.7 |
| 288 | 1983.8 → 3077.2 |

## Warp GPU: initial recursive → optimized

These additional paired runs isolate this optimization from the initial recursive
PR implementation, including the new block defaults and GPU solve.

| DOFs | Batch | Time (ms/batch) | Speedup |
| ---: | ---: | ---: | ---: |
| 54 | 1 | 0.620 → 0.544 | 1.14× |
| 54 | 1024 | 2.646 → 1.558 | 1.70× |
| 96 | 1 | 1.108 → 0.841 | 1.32× |
| 96 | 1024 | 8.176 → 3.411 | 2.40× |
| 136 | 1 | 1.877 → 1.636 | 1.15× |
| 136 | 1024 | 15.392 → 8.975 | 1.72× |
| 288 | 1 | 5.833 → 2.898 | 2.01× |
| 288 | 1024 | 63.389 → 28.514 | 2.22× |

## Numerical agreement and validation

CPU: **13/15** workload comparisons pass the unchanged forward-dynamics tolerance (relative L2 1e-7, or absolute RMS 1e-10). GPU vs original: **20/20** workload comparisons pass the unchanged forward-dynamics tolerance (relative L2 1e-7, or absolute RMS 1e-10). GPU vs initial recursive: **8/8** workload comparisons pass the unchanged forward-dynamics tolerance (relative L2 1e-7, or absolute RMS 1e-10). GPU agreement is checked separately for every environment, at two different states.

- 576 DOFs, jvp, jax, batch 1: maximum relative error 1.518e-07.
- 576 DOFs, vjp, jax, batch 1: maximum relative error 1.123e-06.

The 576-DOF monomial-basis mass system is extremely ill-conditioned (condition
number about 1.86e11). The refreshed independent conditioning diagnostic found
mass/RHS directional terms agreeing within 1.5e-15, scaled primal residuals
below 1.6e-17, and scaled tangent residuals below 3.2e-16 for both implementations. Those observations support roundoff
amplification as an explanation; they do not establish a high-precision ground
truth. Numerical tolerance failures are retained, rather than reclassified as
passes. See `gvs_optimized_conditioning.json` and
`check_gvs_production_conditioning.py` for the diagnostic.

The optimized code passes 43 Warp GPU tests covering public APIs, diagonal/full
inertias, floating bases, column striding, packed/mixed worlds and fused actuation;
12 recursive JAX CPU tests including state/parameter differentiation; 32 backend
configuration checks; and three native Warp CPU checks. Ruff and diff whitespace
checks pass.

## Reproduce

```bash
mkdir -p /tmp/soromox-gvs-previous /tmp/soromox-gvs-preopt
git archive c53d4aea | tar -x -C /tmp/soromox-gvs-previous
git archive 09fa70fc | tar -x -C /tmp/soromox-gvs-preopt
PYTHONPATH=src JAX_PLATFORMS=cpu python tools/benchmarks/benchmark_gvs_production.py \
  --baseline-root /tmp/soromox-gvs-previous --paired \
  --cases three_links eight_links mixed long16 long32 --operations forward \
  --iterations 100 --repeats 9 --output cpu.json
PYTHONPATH=src JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.40 \
  python tools/benchmarks/benchmark_gvs_production.py \
  --baseline-root /tmp/soromox-gvs-previous --device gpu --backend warp --paired \
  --batch 1024 --cases order3 three_links eight_links mixed long16 \
  --operations forward --modes primal --iterations 30 --repeats 9 --output gpu.json
```

Repeat the GPU command for batches 1, 64 and 256. To isolate this follow-up,
use `/tmp/soromox-gvs-preopt` as the baseline. The optional
`profile_gvs_recursive.py` helper documents the warmed Nsight Systems command;
it needs the `nvtx` Python package only for profiling. Raw final results are
`benchmarks/gvs_optimized_*.json`; profiling summaries are
`benchmarks/gvs_profile_initial.csv` and `benchmarks/gvs_profile_optimized.csv`.

Raw data: [CPU](benchmarks/gvs_optimized_cpu.json), [GPU batch 1](benchmarks/gvs_optimized_gpu_b1.json), [GPU batch 64](benchmarks/gvs_optimized_gpu_b64.json), [GPU batch 256](benchmarks/gvs_optimized_gpu_b256.json), [GPU batch 1024](benchmarks/gvs_optimized_gpu_b1024.json); [initial-recursive comparison, batch 1](benchmarks/gvs_optimized_vs_initial_b1.json), [initial-recursive comparison, batch 1024](benchmarks/gvs_optimized_vs_initial_b1024.json); [conditioning](benchmarks/gvs_optimized_conditioning.json).
