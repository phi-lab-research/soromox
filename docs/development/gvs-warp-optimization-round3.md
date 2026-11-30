# Warp optimization experiments, round 3

This log records development trials. The [production report](gvs-recursive-production.md)
and PR description compare only the final recursive implementation with `origin/main`.

The starting recursive revision was `17e9989832bd8be76d2375a11e41944a09abded7`.
`origin/main` was fetched and remained `d82e0814cb0e1c5887499248876092df82039319`.
The hardware and numerical settings match the production report: RTX 5090,
JAX/JAXlib 0.11.0, Warp 1.17.0, FP64, distinct batched states. Complete-call
trials use nine interleaved samples of 30 changing-state forward evaluations,
three warmups, synchronization, and alternating sample order. Compilation is
excluded. Trials run one pair at a time with no competing compute jobs.

## Profile and hypothesis

Nsight Systems captured ten warmed batch-1 evaluations per implementation.
The starting recursive spatial/projection kernel took 3528 µs in the 198-DOF,
four-link, degree-seven, floating-base/full-tip-inertia model, versus 1944 µs
for `origin/main`'s chain kernel. At 24 DOFs, the corresponding values were
99.4 and 61.3 µs. Cell work was similar between implementations. The recursive
kernel serialized projection over every local generalized coordinate within
each spatial column; wide bases made that loop costly. The solve was also a
material part of the small-system runtime.

These are kernel timings from instrumented runs, not the complete-call medians
in the tables below. See [profile data](benchmarks/warp-round3/gvs-r3-profiles.json)
and [profile script](benchmarks/warp-round3/gvs_r3_profiles.py.txt).

## 1. Parallel projection — accepted

Keep the forward/backward spatial sweeps, save each transported composite wrench
in the existing node-history slot, then project independently over output entries.
Each mass entry writes its symmetric counterpart; no atomics or added scratch
arrays are needed. Each coordinate only visits its owning segment's cells or
physical joint. The floating root reads the final composite wrench from its
already-reserved history row. Packed and direct native kernels retain their
integrated projection.

The first working candidate used the existing column-major triangular index
arrays. Against the starting recursive revision:

| Case | DOFs | Batch | Reference → candidate (ms/batch) | Speedup | Agreement |
| --- | ---: | ---: | ---: | ---: | --- |
| order3 | 24 | 1 | 0.316 → 0.264 | 1.198× | True |
| three_links | 54 | 1 | 0.547 → 0.386 | 1.417× | True |
| eight_links | 96 | 1 | 0.835 → 0.648 | 1.289× | True |
| mixed | 136 | 1 | 1.547 → 1.013 | 1.527× | True |
| wide_full | 198 | 1 | 4.359 → 1.348 | 3.234× | True |
| long16 | 288 | 1 | 2.892 → 1.977 | 1.462× | True |
| order3 | 24 | 1024 | 0.538 → 0.486 | 1.106× | True |
| three_links | 54 | 1024 | 1.553 → 1.384 | 1.122× | True |
| eight_links | 96 | 1024 | 3.397 → 3.077 | 1.104× | True |
| mixed | 136 | 1024 | 7.680 → 6.861 | 1.119× | True |
| wide_full | 198 | 1024 | 29.576 → 14.319 | 2.065× | True |
| long16 | 288 | 1024 | 24.238 → 24.504 | 0.989× | True |

Decision: accept the decomposition. All 12 comparisons pass. Gains are largest
for the wide floating/full case, about 3.23× at batch 1 and 2.07× at batch 1024.
The 288-DOF batch-1024 result is effectively neutral. These development ratios
are not used in the PR's comparison against `origin/main`.

## 2. Rectangular, row-major output launch — rejected

Launch `(world, row, column)` and skip the lower triangle, placing adjacent mass
columns together for contiguous history reads. This removes index-array reads,
but wastes threads on the lower triangle and mixes force work into each row.
Against candidate 1:

| Case | DOFs | Batch | Reference → candidate (ms/batch) | Speedup | Agreement |
| --- | ---: | ---: | ---: | ---: | --- |
| order3 | 24 | 1024 | 0.485 → 0.561 | 0.866× | True |
| three_links | 54 | 1024 | 1.387 → 1.636 | 0.848× | True |
| wide_full | 198 | 1024 | 14.330 → 14.661 | 0.977× | True |
| long16 | 288 | 1024 | 24.519 → 25.386 | 0.966× | True |

Decision: reject. The smaller systems regress about 15–18% in wall time at
batch 1024; the other two cases also regress. The fixed-base batch-1 screen was
neutral. Its first floating launch still had the previous two-dimensional grid,
which failed the finite-output check; that wiring error was fixed before the
complete batch-1024 run. The failed run is retained as a diagnostic log, not as
a valid performance result.

The final layout uses the compact column-major triangle, computes its row/column
indices directly, and places force entries after the triangle. This preserves
the legacy contract that upper-index arrays are unused. The full correctness
suite and the final interleaved `origin/main` sweep validate this layout.

## 3. Small CUDA mass solve — rejected to keep a uniform solve policy

An isolated solve screen compared symmetrized Cholesky and pivoted LU on 6-,
24- and 54-DOF mass matrices at batches 1, 64, 256 and 1024. At 24 DOFs, LU was
1.31× faster at batch 1 and 1.43× at batch 1024; at 54 DOFs Cholesky won those
two cases. Six-DOF batched solve-only results were mixed, so selection was based
on complete forward-dynamics trials rather than the isolated solve alone.

The complete-call comparison uses the computed triangular projection in both
workers; the only numerical change is LU for CUDA systems with at most 32
velocities. Other devices and larger systems keep Cholesky:

| Case | DOFs | Batch | Reference → candidate (ms/batch) | Speedup | Agreement |
| --- | ---: | ---: | ---: | ---: | --- |
| constant | 6 | 1 | 0.192 → 0.152 | 1.266× | True |
| order3 | 24 | 1 | 0.259 → 0.233 | 1.110× | True |
| constant | 6 | 1024 | 0.220 → 0.216 | 1.019× | True |
| order3 | 24 | 1024 | 0.488 → 0.425 | 1.150× | True |

Decision: reject the production cutoff. Four comparisons pass; the 6-DOF
batch-1024 change is near neutral, and the other cases improve. The user preferred
to avoid a new size-based solver branch for these gains. Existing shared dynamics
helpers and `SoftRobot` select solvers by device, but have no Cholesky/LU size
cutoff. GVS therefore retains Cholesky on CPU and GPU. The final benchmark sweep
was restarted after removing the cutoff; partial timings with LU are excluded.
Solve tests check the implicit mass equation, JVP, VJP duality, and nested
batching at 6, 24 and 54 dimensions on CPU and CUDA, including a rerun with the
final Cholesky policy.
The [solve-only data](benchmarks/warp-round3/gvs-r3-solve.json) and
[script](benchmarks/warp-round3/gvs_r3_solve.py.txt) are retained.

## Reproduction and final verification

The patches below apply independently to the starting recursive revision:

- [Indexed parallel projection](benchmarks/warp-round3/projection-indexed.patch)
- [Rejected row-major projection](benchmarks/warp-round3/projection-row-major.patch)
- [Computed triangular projection](benchmarks/warp-round3/projection-computed.patch)
- [Rejected computed projection plus small CUDA LU](benchmarks/warp-round3/projection-small-lu.patch)

The final production source includes documentation and test refinements beyond
these trial patches. Raw JSON records per-worker source hashes, samples,
numerical agreement and memory. The saved candidate trees were checked against
those hashes. The initial failed row-major screen is explicitly excluded from
that complete-candidate hash check.

The final sweep adds a 6-DOF system and measures all seven cases at batches
1, 64, 256 and 1024 against an exact `origin/main` archive. The production report
contains those wall times and absolute memory sizes. The new projection uses
the same scratch allocation contract; recursive history still consumes more
array memory than the original quadrature implementation.

A subsequent attempt at the final sweep encountered an unrelated GPU job. Batch-64
sample spreads exceeded 2×, so that attempt was stopped. Its batch-1 and batch-64
files are retained as `contended-main-b*.json` and `*.log.txt`, excluded from the published
performance tables. The benchmark now rejects a pair if unrelated GPU compute
processes are present before or after timing. The rejection and allowed-PID
paths were checked against the live competing processes without changing them.
The full sweep was rerun after the other jobs finished; all 28 comparisons passed.
