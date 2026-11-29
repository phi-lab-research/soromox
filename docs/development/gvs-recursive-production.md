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
saved with the measurements.

FP64 is used throughout. Timing excludes compilation, uses three warmups,
changes both configuration and velocity in a compiled loop, synchronizes the
result, and reports the median per forward-dynamics evaluation. Batch timings
are for the whole batch. JVP and VJP workloads include the primal plus one
normalized state derivative product, rather than a full Jacobian. Model
parameters remain differentiable, but parameter-gradient timings are outside
this comparison.

CPU results use one pinned core of an Intel Core Ultra 9 285K. GPU results use
an NVIDIA RTX 5090 with other applications still resident; they are shared-GPU
measurements. All test processes started for this migration finish before the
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
