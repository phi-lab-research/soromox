# CPU memory and differentiation benchmarks for recursive GVS

This compares the existing JAX assembly with the recursive JAX prototype in
`src/soromox/systems/gvs/recursive.py`. It measures the mechanics assembly
`(M, Cv, G)` and the full forward-dynamics state derivative, including passive
forces and the dense solve. Both use the same model, state, CPU core and FP64.

## Workloads and interpretation

Each workload has three modes:

- **Primal**: evaluate the function.
- **JVP**: evaluate the function and one forward-mode directional derivative
  with respect to both configuration and generalized velocity.
- **VJP**: evaluate the function and one reverse-mode pullback to both
  configuration and generalized velocity, with a fixed dense output cotangent.

JVP and VJP include the primal evaluation. They measure derivative products,
not the cost of constructing an entire Jacobian. Model parameters are held
constant. There are no custom derivative rules specific to the recursive path.
The input direction and output cotangent are deterministic, nonzero, and scaled
by the square root of their dimension. Both implementations use identical seeds.

Each implementation/case/workload runs in a fresh subprocess pinned to core 0.
Persistent compilation caching is disabled. Scalar compilation and compiled-loop
compilation are timed separately. The primal output shape is traced during setup
to construct the cotangent; reported compilation times start after this setup.
Three warmups precede seven timed repetitions of 100 changing-state evaluations
(20 for the 768-DOF assembly case). All output entries are consumed, and outputs
are synchronized. The median per evaluation excludes compilation and Python
dispatch. Synchronous scalar API latency is also recorded. Implementation order
alternates between workload pairs; there are no simultaneous benchmark workers.

Agreement is checked at two states, for every primal and derivative output.
The criterion for each array is
`norm(error) <= 1e-10 * sqrt(array.size) + rtol * norm(reference)`, with
`rtol=1e-8` for mechanics assembly and `rtol=1e-7` for forward dynamics.
Every error and check outcome is retained, including any failures. These are
comparisons between implementations, not independent physical validation.

## Memory measures

**Compiled buffers** are XLA's scalar-executable argument + output + temporary
bytes minus aliased bytes, as reported by `Compiled.memory_analysis()`. This
estimates the buffers needed for execution. It excludes compiler/runtime state,
allocator retention, and additional live Python/JAX arrays. It is not a complete
accounting of executable storage or closed-over model constants. The JSON also
records temporary bytes separately and the compiled-loop buffer requirements.
The estimate is not a measurement of total process RSS.

**Process peak RSS** is Linux `ru_maxrss` in a fresh worker, recorded after the
timed execution. It includes imports, model construction, both compilations,
runtime caches, and execution. It therefore measures the memory needed to run
this benchmark from a fresh process, rather than the dynamics working storage
alone. Scalar and loop executables, two validation snapshots, and model arrays
remain live. These outputs have the same sizes within each implementation pair.
The parent additionally samples RSS every 5 ms, recording peaks separately for
setup, compilation, and scalar/loop execution. Execution-phase RSS still includes
retained compiler and allocator memory; transient peaks shorter than the sampling
interval may be missed. No subtraction of process RSS is used to claim isolated
kernel memory usage.

## Reproduce

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu python tools/benchmarks/benchmark_gvs_recursive_ad.py \
  --cases eight_links long32 long16 mixed --iterations 100 --repeats 7 \
  --output docs/development/benchmarks/gvs_recursive_cpu_ad.json
PYTHONPATH=src JAX_PLATFORMS=cpu python tools/benchmarks/benchmark_gvs_recursive_ad.py \
  --cases long64 --operations terms --iterations 20 --repeats 7 \
  --output docs/development/benchmarks/gvs_recursive_cpu_ad_large.json
```

`--resume` skips completed pairs and requires matching source hashes and settings.
Each pair is saved immediately. The larger homogeneous models extend the existing
benchmark generator: 16/32 links use order 2 and seven quadrature points per link;
64 links use order 1 and five points. Every link has all six strain components.
Length and intrinsic strain follow the same segment-index dependence as the
original benchmark, so the larger cases also represent longer physical robots.

## Results

The sweep covers 96, 136, 288, 576 and 768 velocity DOFs. Assembly is measured
at all five sizes; full forward dynamics is measured through 576 DOFs. Every
measured workload executes faster with recursion on this single-core CPU setup.

| Mode (primal included) | Assembly speedup | Full forward-dynamics speedup |
|---|---:|---:|
| Primal | 1.50–4.39× | 1.38–2.63× |
| JVP | 1.37–4.50× | 1.26–1.96× |
| VJP | 1.73–2.53× | 1.55–1.89× |

The scalar executable's compiled buffers increase to **1.74–3.59×** the previous
requirement for primal evaluation and **1.57–2.70×** for JVP evaluation, combining
both workloads. VJP buffers decrease by **29–42%**. Process peak RSS is similar
or lower in these runs because it also contains substantial setup/compiler/runtime
memory. For example, the 768-DOF JVP has essentially equal process peaks (3,456
versus 3,450 MiB), despite compiled buffers increasing from 29.2 to 77.3 MiB.
Each RSS peak comes from one fresh process, rather than repeated independent
process trials; small differences should not be interpreted as robust gains.

**25 of 27 workload pairs pass the declared numerical comparison criteria.**
The 576-DOF forward-dynamics JVP and VJP fail the `1e-7` tolerance, with maximum
relative discrepancies of `1.52e-7` and `5.61e-7`, respectively. Their timing
entries are marked with †. All assembly-only checks pass. The diagnostic below
finds a mass condition number near `1.86e11`, coefficient/derivative agreement
near `1e-15`, and small differentiated-equation residuals in both paths. It
supports solve sensitivity as an explanation, without establishing either
implementation as the more accurate reference.

Intel Core Ultra 9 285K, core 0, JAX 0.11.0, Python 3.12.13, float64.
All times below are microseconds per evaluation inside the compiled loop.
JVP/VJP times include the primal. Memory values are MiB (2^20 bytes).

### Mechanics assembly: execution time

| Model | DOFs | Mode | Current (µs) | Recursive (µs) | Speedup |
|---|---:|---|---:|---:|---:|
| 8 links | 96 | PRIMAL | 223.34 | 133.51 | 1.67× |
| 8 links | 96 | JVP | 671.01 | 417.30 | 1.61× |
| 8 links | 96 | VJP | 1034.12 | 515.92 | 2.00× |
| 6 mixed links | 136 | PRIMAL | 366.25 | 244.85 | 1.50× |
| 6 mixed links | 136 | JVP | 1066.10 | 778.05 | 1.37× |
| 6 mixed links | 136 | VJP | 1697.54 | 979.98 | 1.73× |
| 16 links | 288 | PRIMAL | 1880.11 | 933.66 | 2.01× |
| 16 links | 288 | JVP | 5937.25 | 2854.85 | 2.08× |
| 16 links | 288 | VJP | 8993.91 | 3710.58 | 2.42× |
| 32 links | 576 | PRIMAL | 13782.82 | 3906.18 | 3.53× |
| 32 links | 576 | JVP | 40597.57 | 12530.20 | 3.24× |
| 32 links | 576 | VJP | 51453.08 | 20326.37 | 2.53× |
| 64 links | 768 | PRIMAL | 41673.81 | 9482.37 | 4.39× |
| 64 links | 768 | JVP | 133041.73 | 29540.40 | 4.50× |
| 64 links | 768 | VJP | 129864.69 | 55810.33 | 2.33× |

### Mechanics assembly: memory

Each pair is **current → recursive**. RSS includes setup and compilation.

| Model | Mode | XLA compiled buffers (MiB) | Process peak RSS (MiB) |
|---|---|---:|---:|
| 8 links | PRIMAL | 0.32 → 0.75 | 1609.7 → 1507.3 |
| 8 links | JVP | 0.70 → 1.33 | 1842.1 → 1617.0 |
| 8 links | VJP | 2.98 → 2.02 | 2180.1 → 1728.9 |
| 6 mixed links | PRIMAL | 0.69 → 1.34 | 1783.9 → 1726.7 |
| 6 mixed links | JVP | 1.51 → 2.66 | 2008.5 → 1923.4 |
| 6 mixed links | VJP | 6.02 → 3.73 | 2275.9 → 2071.7 |
| 16 links | PRIMAL | 2.10 → 5.86 | 1883.0 → 1781.6 |
| 16 links | JVP | 4.74 → 11.68 | 2094.8 → 1904.3 |
| 16 links | VJP | 20.98 → 14.04 | 2390.6 → 2023.3 |
| 32 links | PRIMAL | 7.44 → 23.11 | 2454.6 → 2334.0 |
| 32 links | JVP | 17.07 → 46.15 | 2559.7 → 2466.5 |
| 32 links | VJP | 78.59 → 52.98 | 2895.6 → 2576.7 |
| 64 links | PRIMAL | 12.64 → 45.39 | 3412.5 → 3269.1 |
| 64 links | JVP | 29.19 → 77.33 | 3455.9 → 3450.1 |
| 64 links | VJP | 146.02 → 102.94 | 3833.1 → 3554.3 |

### Full forward dynamics: execution time

| Model | DOFs | Mode | Current (µs) | Recursive (µs) | Speedup |
|---|---:|---|---:|---:|---:|
| 8 links | 96 | PRIMAL | 243.18 | 151.49 | 1.61× |
| 8 links | 96 | JVP | 783.67 | 537.30 | 1.46× |
| 8 links | 96 | VJP | 1120.81 | 642.39 | 1.74× |
| 6 mixed links | 136 | PRIMAL | 412.06 | 298.56 | 1.38× |
| 6 mixed links | 136 | JVP | 1334.54 | 1061.63 | 1.26× |
| 6 mixed links | 136 | VJP | 1993.14 | 1284.27 | 1.55× |
| 16 links | 288 | PRIMAL | 2156.79 | 1236.44 | 1.74× |
| 16 links | 288 | JVP | 8088.87 | 5143.47 | 1.57× |
| 16 links | 288 | VJP | 11581.42 | 6338.26 | 1.83× |
| 32 links | 576 | PRIMAL | 15674.22 | 5953.71 | 2.63× |
| 32 links | 576 | JVP † | 56156.58 | 28627.89 | 1.96× |
| 32 links | 576 | VJP † | 68134.79 | 36120.05 | 1.89× |

### Full forward dynamics: memory

Each pair is **current → recursive**. RSS includes setup and compilation.

| Model | Mode | XLA compiled buffers (MiB) | Process peak RSS (MiB) |
|---|---|---:|---:|
| 8 links | PRIMAL | 0.32 → 0.68 | 1635.3 → 1520.5 |
| 8 links | JVP | 0.72 → 1.25 | 1883.3 → 1647.7 |
| 8 links | VJP | 2.98 → 1.76 | 2219.9 → 1777.0 |
| 6 mixed links | PRIMAL | 0.69 → 1.20 | 1801.6 → 1751.8 |
| 6 mixed links | JVP | 1.52 → 2.39 | 2046.4 → 1962.6 |
| 6 mixed links | VJP | 6.01 → 3.55 | 2319.6 → 2137.2 |
| 16 links | PRIMAL | 2.11 → 5.23 | 1902.6 → 1805.5 |
| 16 links | JVP | 4.75 → 10.44 | 2136.0 → 1938.2 |
| 16 links | VJP | 21.01 → 12.48 | 2433.0 → 2092.6 |
| 32 links | PRIMAL | 7.45 → 20.59 | 2474.4 → 2365.3 |
| 32 links | JVP | 17.09 → 41.11 | 2614.5 → 2512.5 |
| 32 links | VJP | 80.17 → 46.91 | 2953.1 → 2609.3 |

### Numerical agreement

25 of 27 workload pairs passed the declared comparison criteria at both states.

| Model | Workload | Mode | Largest relative L2 error | Passed |
|---|---|---|---:|---|
| 8 links | forward | PRIMAL | 2.35e-10 | yes |
| 8 links | forward | JVP | 2.35e-10 | yes |
| 8 links | forward | VJP | 3.06e-10 | yes |
| 8 links | terms | PRIMAL | 7.28e-16 | yes |
| 8 links | terms | JVP | 7.53e-16 | yes |
| 8 links | terms | VJP | 1.31e-15 | yes |
| 6 mixed links | forward | PRIMAL | 1.08e-08 | yes |
| 6 mixed links | forward | JVP | 2.62e-08 | yes |
| 6 mixed links | forward | VJP | 1.59e-08 | yes |
| 6 mixed links | terms | PRIMAL | 1.42e-15 | yes |
| 6 mixed links | terms | JVP | 1.53e-15 | yes |
| 6 mixed links | terms | VJP | 1.95e-15 | yes |
| 16 links | forward | PRIMAL | 2.70e-09 | yes |
| 16 links | forward | JVP | 4.28e-09 | yes |
| 16 links | forward | VJP | 1.33e-08 | yes |
| 16 links | terms | PRIMAL | 2.30e-15 | yes |
| 16 links | terms | JVP | 2.30e-15 | yes |
| 16 links | terms | VJP | 2.30e-15 | yes |
| 32 links | forward | PRIMAL | 9.84e-08 | yes |
| 32 links | forward | JVP | 1.52e-07 | NO |
| 32 links | forward | VJP | 5.61e-07 | NO |
| 32 links | terms | PRIMAL | 4.56e-15 | yes |
| 32 links | terms | JVP | 4.56e-15 | yes |
| 32 links | terms | VJP | 4.56e-15 | yes |
| 64 links | terms | PRIMAL | 3.03e-15 | yes |
| 64 links | terms | JVP | 3.03e-15 | yes |
| 64 links | terms | VJP | 7.64e-15 | yes |

Errors above include all primal and derivative arrays; the raw results retain each array separately.

### The 576-DOF solve sensitivity

JVP and VJP of full forward dynamics at 576 DOFs fail the declared `1e-7`
comparison tolerance. Their timings are retained and marked with †. The
assembly-only derivatives pass. The follow-up diagnostic uses the measured
JVP/VJP snapshots and compares both solutions against the original symmetric
mass matrix and RHS.

| State scale | Mass condition number | Largest coefficient relative error | Largest scaled tangent residual |
|---:|---:|---:|---:|
| 1.0 | 1.857e+11 | 1.47e-15 | 2.86e-16 |
| 0.7 | 1.859e+11 | 1.38e-15 | 3.16e-16 |

Here the coefficients are `M`, `rhs`, `dM` and `drhs`. The tangent check is
`M @ da + dM @ a - drhs`, normalized by `norm(M) * norm(da) + norm(dM) * norm(a) + norm(drhs)`,
using Frobenius matrix norms and Euclidean vector norms. The CPU solve
symmetrizes M, and the diagnostic applies the same symmetrization to M and dM.
The small coefficient discrepancies and residuals are consistent with roundoff
amplification by the ill-conditioned solve. Neither implementation is an
independent high-precision reference, and these results do not establish which
forward-dynamics derivative is more accurate.

The JVP/VJP duality check also shows floating-point sensitivity within each
implementation: relative discrepancies range from roughly `1e-7` to `5e-7`.
The failed agreement checks have not been waived or rerun with looser tolerances.
Long-horizon integration and full Jacobians are outside this benchmark.

[Conditioning and residual diagnostics](benchmarks/gvs_recursive_cpu_ad_conditioning.json)
include both states and both implementations. Recompute coefficients and JVP
residuals with:

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu python tools/benchmarks/check_gvs_recursive_ad_residuals.py \
  --output /tmp/gvs-recursive-ad-conditioning.json
```

### Raw results

- [gvs_recursive_cpu_ad.json](benchmarks/gvs_recursive_cpu_ad.json)
- [gvs_recursive_cpu_ad_large.json](benchmarks/gvs_recursive_cpu_ad_large.json)

These files include source hashes, all timing samples, scalar and loop compilation
times, scalar API latency, separate temporary-buffer sizes, and sampled RSS by
execution stage. The numerical implementation is unchanged by this benchmark.

The standalone diagnostic command was verified to reproduce the saved coefficient
errors and primal/tangent residuals. Ruff lint and formatting checks passed for
both new Python tools.
