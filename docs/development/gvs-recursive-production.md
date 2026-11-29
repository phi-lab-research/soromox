# Production recursive GVS dynamics

GVS now uses the virtual-joint formulation in both production backends. Each
Magnus integration cell shares its rod's generalized coordinates. Motion and
body Jacobians propagate forward; spatial inertia actions and velocity/gravity
wrenches propagate backward and project onto local coordinate rows. JAX uses
scans and per-rod contractions. Warp uses a cooperative block per environment
and a shared implementation for fixed/floating and diagonal/full inertia.

`dynamics_terms`, forward dynamics, inertia, gravity, and explicit Coriolis
matrix queries use the recursive assembly. Public inverse dynamics uses a
value-only sweep and adds the existing passive effort. State layouts,
actuation, external effort, auxiliary state derivatives, and dense solvers
retain their existing conventions. Pose and Jacobian queries at arbitrary
abscissae continue to use the common local Magnus operators and their existing
public sampling interfaces. Warp differentiation continues to select JAX.

The old production dynamics accumulators have been removed. Homogeneous,
packed, mixed fixed/floating, and fused actuation Warp entry points share the
new sweep. Native Warp clients must allocate the larger node-history buffers
through `chain_outputs()` and recapture existing graphs; see the
[allocation contract](../api/execution/warp/gvs.md#recursive-dynamics-workspaces).

## Comparison method

The reference source is commit `c53d4aea`, whose production GVS JAX and Warp
implementations are unchanged from `origin/main` at `d82e0814`. The prototype
module in that reference tree is never called by the production benchmark.
`benchmark_gvs_production.py` imports each implementation from its own source
tree in a fresh process and calls the public methods with explicit backends.
Source hashes, raw samples, output comparisons and environment details are
saved with the measurements. In the JSON, `current` denotes the previous
implementation and `recursive` denotes the migrated production implementation.

FP64 is used throughout. Timing excludes compilation, uses three warmups,
changes both configuration and velocity in a compiled loop, synchronizes the
result, and reports the median per forward-dynamics evaluation. Batch timings
are for the whole batch. JVP and VJP workloads include the primal plus one
normalized state derivative product, rather than a full Jacobian. Model
parameters remain differentiable, but parameter-gradient timings are outside
this comparison.

CPU results use one pinned core of an Intel Core Ultra 9 285K. GPU results use
an NVIDIA RTX 5090 with other applications still resident; they are shared-GPU
measurements. All GPU test processes started for this migration finish before the
final GPU sweep. No unrelated processes are stopped.

Memory quantities have different scopes:

- **Executable buffers:** XLA arguments + outputs + temporaries - aliases for
  the compiled public call. Warp's caller-owned scratch arrays are included.
  Constants, compiled code, CUDA contexts and library allocations are excluded.
- **Host peak RSS:** process high-water mark including model setup, scalar and
  loop compilation, validation, and execution. It is not execution-only memory.
- **GPU allocator peak:** JAX's peak bytes in use across the fresh worker,
  including model setup and compilation. CUDA/Warp allocations outside JAX
  are excluded. Setup can dominate small workloads.
- **GPU process reservation:** `nvidia-smi` memory for this worker after
  execution, including its CUDA context, libraries and allocator pools. This
  is a snapshot, not a measured physical peak; other processes are excluded.

## Reproduce

Extract the previous revision without changing the working checkout:

```bash
mkdir -p /tmp/soromox-gvs-previous
git archive c53d4aea | tar -x -C /tmp/soromox-gvs-previous
PYTHONPATH=src JAX_PLATFORMS=cpu python tools/benchmarks/benchmark_gvs_production.py \
  --baseline-root /tmp/soromox-gvs-previous \
  --cases eight_links mixed long16 long32 --operations forward \
  --iterations 100 --repeats 7 --output cpu.json
PYTHONPATH=src JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 \
  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40 \
  python tools/benchmarks/benchmark_gvs_production.py \
  --baseline-root /tmp/soromox-gvs-previous --device gpu --backend warp \
  --batch 256 --cases three_links eight_links mixed long16 \
  --operations forward --modes primal --iterations 30 --repeats 9 \
  --output warp-gpu-256.json
```

The earlier prototype benchmark scripts deliberately reject use on migrated
source, because their two entry points would otherwise compare the same code.
Their historical results remain available in the earlier reports.

## JAX CPU results

The complete production forward-dynamics call improves by **1.32–2.54×** in
these four systems. JVP improves by **1.25–2.00×** and VJP by **1.65–1.86×**.
Primal buffers increase **1.74–2.76×**, and JVP buffers **1.57–2.41×**; VJP
buffers decrease **40–42%**. Whole-process host RSS is lower or similar, because
compilation and runtime memory dominate the small executable buffers.

All arrows below run from previous to recursive. Timings are microseconds;
parentheses in the workload column flag a failed numerical comparison.

| DOFs | Workload | Time (µs), previous → recursive | Speedup | Executable buffers (MiB) | Host peak RSS (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 96 | Forward | 245.7 → 152.5 | 1.61× | 0.32 → 0.68 | 1634 → 1529 |
| 96 | Primal + JVP | 807.0 → 548.2 | 1.47× | 0.72 → 1.25 | 1877 → 1645 |
| 96 | Primal + VJP | 1339.8 → 719.9 | 1.86× | 2.98 → 1.76 | 2217 → 1779 |
| 136 | Forward | 416.5 → 315.5 | 1.32× | 0.69 → 1.20 | 1805 → 1761 |
| 136 | Primal + JVP | 1360.5 → 1084.2 | 1.25× | 1.52 → 2.39 | 2047 → 1968 |
| 136 | Primal + VJP | 2189.4 → 1324.7 | 1.65× | 6.01 → 3.55 | 2305 → 2135 |
| 288 | Forward | 2299.8 → 1238.6 | 1.86× | 2.11 → 5.23 | 1906 → 1600 |
| 288 | Primal + JVP | 8107.8 → 5280.1 | 1.54× | 4.75 → 10.44 | 2127 → 1925 |
| 288 | Primal + VJP | 11259.4 → 6121.2 | 1.84× | 21.01 → 12.48 | 2235 → 2073 |
| 576 | Forward | 15530.5 → 6116.1 | 2.54× | 7.45 → 20.59 | 2469 → 2466 |
| 576 | Primal + JVP (tolerance missed) | 56957.3 → 28434.2 | 2.00× | 17.09 → 41.11 | 2629 → 2497 |
| 576 | Primal + VJP (tolerance missed) | 65212.1 → 35660.3 | 1.83× | 80.17 → 46.91 | 2907 → 2595 |

[Raw CPU measurements](benchmarks/gvs_production_cpu.json) contain all samples,
compile times, stage-sampled RSS, memory fields, and two-state comparisons.

Ten of twelve workload comparisons pass the declared relative norm tolerance
of `1e-7` plus `1e-10` absolute RMS. The 576-DOF JVP and VJP comparisons fail:
their maximum relative errors are **1.52e-7** and **1.12e-6**, respectively.
The 576-DOF primal difference is **9.84e-8**, close to that tolerance. These
failures are reported rather than hidden by loosening the comparison threshold.

A separate [conditioning diagnostic](benchmarks/gvs_production_conditioning.json)
recomputed each production implementation in its own process. The mass-matrix
condition number is approximately **1.86e11**. Mass, right-hand side, and their
directional derivatives agree within **1.5e-15** relative error. Scaled primal
residuals are below **1.6e-17** and scaled tangent residuals below **3.2e-16**
against the previous implementation's coefficients. Both implementations show
JVP/VJP duality discrepancies of order `1e-7` on this case. This supports
roundoff amplification by the ill-conditioned solve as the explanation; it
is not a higher-precision accuracy guarantee.

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu python tools/benchmarks/check_gvs_production_conditioning.py \
  --baseline-root /tmp/soromox-gvs-previous \
  --output conditioning.json
```

## Validation and compatibility

- CPU mechanics: 224 passing checks across the main run and its continuation,
  with three skips. An assertion tied to the former gravity implementation was
  updated to require the recursive assembly; numerical checks were retained.
- Focused recursive tests: 12 passed, including general joint/basis families,
  full sectional and tip inertia, floating bases, direct quadrature and
  inverse-dynamics identities, parameter updates, and state JVP/VJP in both
  derivative modes.
- GPU execution: 41 checks passed; all 14 checks selected for the final Warp
  optimization also passed. Coverage includes fixed/floating, diagonal/full,
  packed and mixed worlds, batching, fused actuation, and native allocations.
- Ruff and whitespace checks pass for the changed code.

The recursive formulation still forms and solves a dense generalized mass
matrix. Its speedup is workload dependent, and storing node history increases
primal memory. Removing the old assembly does not remove the conditioning
limitations of a large dense solve. Native Warp allocation changes are described
above; public GVS method signatures and backend selection are preserved.
