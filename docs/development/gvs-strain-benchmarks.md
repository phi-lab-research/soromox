# GVS strain parameterization benchmarks

Initial measurements were taken on 2026-12-09; the current analytical-motion
and CUDA sweeps are recorded below for 2026-12-10. The
baseline is `origin/main` at `d87f35feb43e60f24649bb41cbfb15fc7678ff86`.
The [raw results](benchmarks/gvs-strain-parameterizations.json) include every query,
compiler cost summaries (FLOPs, transcendental operations, and bytes accessed),
source digest, environment, validation errors, and the
preliminary GPU latency runs. The benchmark script is
[`benchmark_gvs_linear_interface.py`](../../tools/benchmarks/benchmark_gvs_linear_interface.py).

## Method

- Intel Core Ultra 9 285K; CPU runs pinned to core 0, sequentially.
- NVIDIA GeForce RTX 5090; native CUDA graph measurements also use host core 0.
- Python 3.12.13, JAX/JAXlib 0.11.0, Equinox 0.13.7, Warp 1.17.0, FP64.
- Wall-clock results are medians of 500 synchronized evaluations after compilation
  and five warmups. Construction is one separately timed call per model size.
- Native graph results use CUDA events around 20 cell/chain evaluations per replay,
  with 500 replay measurements divided by 20. Fixed-joint operators and local state
  gathers are prepared once. They exclude JAX dispatch, host/device copies, material
  projection, and the acceleration solve. They are not end-to-end forward-dynamics times.
- Ordinary JAX/Warp dynamics-term queries return the mass matrix, velocity bias,
  and gravity effort. Forward dynamics includes material forces and the solve.
- Every tip-pose comparison is value-only for both fixed and configuration-dependent
  parameterizations: the same public operation and output, with no requested
  Jacobian or derivative product. This compares the cost users encounter at
  matching model dimensions, including each implementation's optimizations;
  it does not isolate the cost of the strain formulas themselves.
- All models have fixed roots/joints, 0.2 m circular links, 0.02 m radii, density
  1000 kg/m³, Young's/shear moduli 2000/1000 Pa, damping coefficient 0.01, and
  five quadrature points per segment in the original measurements. The matched
  comparison below additionally measures nine points. These are small representative layouts;
  the measurements do not establish a bound for all model sizes or quadrature choices.

## JAX CUDA intermediate reuse and larger chains (2026-12-10)

CUDA graph node tracing identified large generated fusion kernels in local SE(3)
evaluation and body inertia assembly. The four-segment sigmoid baseline spends
about 34 microseconds in a local fused kernel and 82 microseconds in the body-action
fusion. The fixed-basis body-action fusion also costs about 79 microseconds.
Solver kernel costs are nearly identical for the two fields. Generated local/body
fusions contain over 400/500 intermediate instructions, including producer
expressions expanded into their consumers.

CUDA now materializes local SE(3) operands before motion projection and completed
motion histories before body inertia actions. Summed kernel time per query drops
from 300.62 to 254.99 microseconds for fixed Legendre and from 411.42 to 343.83
microseconds for sigmoid. Kernel counts increase from 93 to 97 and from 138 to
142: extra launches are outweighed by cheaper kernels. These sums exclude gaps
and host overhead; synchronized end-to-end latencies are reported below.
The compiler boundaries preserve the equations and differentiation rules. CPU
retains its previous fusion choices. An attempted rewrite of material contractions
as elementwise reductions did not consistently improve complete forward dynamics
and was rejected.

The 16-segment measurements exposed a separate scheduling limit. The shared
48-coordinate cutoff sent 96-coordinate CUDA models through recursive assembly.
The reuse boundaries alone were approximately neutral for these larger models.
CUDA now uses parallel motion/projection through **96 velocity coordinates**;
CPU general fields retain the **48-coordinate** limit and CPU fixed bases retain
recursive assembly. Models above the device-specific limit remain recursive.
The limits bound quadratic projection work and memory; they are measured coverage
limits, not a claim of an optimal crossover on every device or batch size.

The final matched sweep uses six coordinates and nine Gauss points per segment,
500 warmed synchronized queries, and milliseconds for the whole query:

| Segments | Field | Single state before → after | Batch 32 before → after |
| ---: | --- | ---: | ---: |
| 4 | linear | 0.33571 → 0.28903 | 0.74416 → 0.63339 |
| 4 | sigmoid | 0.57532 → 0.50392 | 0.69637 → 0.64143 |
| 4 | gaussian | 0.57609 → 0.50642 | 0.69873 → 0.64871 |
| 4 | mixed | 0.62757 → 0.56151 | 0.70351 → 0.64113 |
| 16 | linear | 3.85250 → 0.67900 | 4.61135 → 2.07756 |
| 16 | sigmoid | 4.16296 → 1.03456 | 4.94120 → 2.16588 |
| 16 | gaussian | 4.20065 → 1.08608 | 4.97099 → 2.19882 |
| 16 | mixed | 4.16990 → 0.97903 | 4.95338 → 2.22152 |

Fixed bases benefit alongside configuration-dependent fields, so lower absolute
latency does not imply that their runtime ratio shrinks. Remaining general work
includes shape, gradient, acceleration-bias evaluation and material projection.
One-, four-, and sixteen-segment final comparisons are retained in the raw report.

Four-segment fresh-process controls (milliseconds):

| Field | Single-state GPU range | CPU single state before → after | CPU batch 32 before → after |
| --- | ---: | ---: | ---: |
| linear | 0.28903–0.31108 | 0.11073 → 0.10923 | 2.44014 → 2.41603 |
| sigmoid | 0.39993–0.50392 | 0.11783 → 0.11532 | 2.27714 → 2.27528 |
| gaussian | 0.48700–0.50642 | — | — |
| mixed | 0.56151–0.57312 | — | — |

GPU ranges contain two process medians, not confidence intervals. The paired CPU
outputs are bitwise identical. The final 16-segment sweep repeats the separate
projection candidate on the final guarded implementation; both runs are retained.

### Numerical effects at sixteen segments

All four final inertial-term comparisons against the recursive baseline pass
`rtol=2e-9, atol=1e-11`. Eight acceleration-array comparisons (four fields, batches
1 and 32) exceed the existing `rtol=3e-8, atol=3e-9` saved-output tolerance; they
are recorded as failures, without widening that tolerance. Inertia condition
numbers range from about `3.6e8` to `3.9e12`, so different summation orders can
amplify small matrix changes. The maximum relative acceleration difference in
norm is `6.30e-07`.

Both recursive and projected accelerations satisfy the independent inverse-dynamics
force balance. The largest normalized residual is `1.50e-17`, using
`||inertial_effort - applied_force|| / (||M|| ||qdd|| + ||rhs||)`.
Here `inertial_effort = M @ qdd + Cqd + G` is evaluated by the separate backward
force recurrence, and `rhs = applied_force - Cqd - G`.
These checks establish agreement of the inertial terms and backward stability;
they do not guarantee componentwise acceleration accuracy in ill-conditioned
models. The shared large-chain tests now check 51, 96 and 99 coordinates and
include a 96-coordinate fixed-basis model, covering both device limits and the
recursive fallback.

[Raw profiling, ablations, repeated controls and validation](benchmarks/gvs-jax-cuda-fusion-boundaries.json)
include exact selections, embedded scripts, candidate patches and source hashes.

## JAX material quadrature reuse (2026-12-10)

The remaining single-state GPU forward-dynamics gap included regeneration of
Gauss–Legendre nodes and weights during material integration. Nsight isolated
14 device-to-host condition reads and 14 stream synchronizations per sigmoid
query in that Newton iteration, including in passive-force-only evaluation.
The fixed-basis material path uses prepared operators and avoids this loop.

Material values and analytical material tangents now reuse the model's normalized
quadrature arrays, sliced to each segment's integration count. Physical lengths,
material operators, strain values and derivatives are still evaluated from current
parameters. This also avoids the loop for energy and damping queries. Fixed-basis
ordinary mechanics retains its cached path. No runtime autodiff is introduced.

Four segments, nine Gauss points and six coordinates per segment; milliseconds
for complete compiled forward-dynamics queries, 500 warmed repetitions:

| Field | One state before → after | Batch 32 before → after |
| --- | ---: | ---: |
| linear | 0.33679 → 0.37703 | 0.74845 → 0.74889 |
| sigmoid | 0.74815 → 0.56814 | 0.75781 → 0.70075 |
| gaussian | 0.75677 → 0.58079 | 0.72356 → 0.69925 |
| mixed | 0.79426 → 0.62976 | 0.88003 → 0.70003 |

The final Nsight capture has no device-to-host condition reads or stream
synchronizations for quadrature. Four-segment single-state repeats are
0.56814–0.57386 ms (sigmoid), 0.57362–0.58079 ms (Gaussian), and
0.62806–0.62976 ms (mixed). The fixed-basis control spans 0.37703–0.41529 ms;
its implementation is unchanged. These measurements reduce the matched
configuration-dependent ratio to 1.51–1.67×, with visible invocation variation.
CPU single-state controls measure 0.11071 → 0.10899 ms for fixed Legendre and
0.11750 → 0.11713 ms for sigmoid. The unchanged fixed-basis CPU batch control
varied from 3.41401 to 2.44843 ms; this is not attributed to the patch.

[Raw profiles, repeat timings, output checks, and test selections](benchmarks/gvs-jax-material-quadrature.json)
record the baseline and current source. The existing shared material/coordinate
and higher-derivative tests check CPU/CUDA mechanics, full sectional operators,
length/material updates, floating bases, and energy/power. The ordinary-dynamics
guard now also forbids quadrature regeneration while tracing forward dynamics.

## Warp CPU derivative reuse (2026-12-10)

CPU profiling isolates the excess configuration-dependent cost in cell preparation.
At four segments and batch 32, reusable native commands spend 1.57 ms in sigmoid
cells versus 0.59 ms in fixed Legendre cells, while both chain stages cost about
1.36 ms. Skipping unrelated terms saves only about 1–2%; separating motion,
adjoint, and tangent loops saves about 11% of sigmoid cell time. Retaining the
analytical term gradients during sampling reduces that cell stage to 0.50 ms.

CPU now reuses the same three coordinate derivatives per term at each Magnus
node as CUDA. It prepares and projects each cell in one launch, with a caller-owned
workspace of 48 bytes per term per cell. No projection workspace is needed on CPU.
Native calls without derivative storage retain a serial fallback with separate
write loops. Fixed bases use their existing cached path and allocate neither
workspace. Normal mechanics uses analytical expressions throughout.

### Paired complete Warp CPU inertial queries

Four segments, nine Gauss points and six coordinates per segment; milliseconds.

| Field | One state before → after | Batch 32 before → after |
| --- | ---: | ---: |
| Fixed Legendre | 0.25148 → 0.24906 | 2.22083 → 2.22221 |
| Sigmoid | 0.29398 → 0.26177 | 3.24427 → 2.16751 |
| Gaussian | 0.28909 → 0.26152 | 3.15905 → 2.15236 |
| Mixed | 0.28931 → 0.25528 | 3.23602 → 2.17074 |

Configuration-dependent batch queries improve by 31.9–33.2%, and now cost
0.97–0.98× fixed Legendre in these matched layouts. Fixed-basis batch latency
changes by +0.06%. The sigmoid CUDA preservation control changes by −0.04%
at batch 32 and +0.24% at batch 128. Native graph timings exclude state gathering,
JAX dispatch, material integration, and solving for acceleration.

The remaining native CPU cost is primarily the shared chain sweep. Single-state
complete queries also include substantial dispatch cost. These measurements do
not establish a performance bound for other coordinate counts or geometries.

Validation passes 59 selected checks (35 CPU, 24 CUDA), covering replay/cache
refresh, independent JAX dynamics, floating/full-inertia recorded gradients,
finite differences, analytical directional products, and public batches through 512.
The [raw artifact](benchmarks/gvs-warp-cpu-derivative-reuse.json) records paired
output checks, exact commands, candidate controls, and final matched GPU results.
Use the shared benchmark's `--native-cpu --native-cell-profile` options to reproduce
resident CPU stage measurements; `--native-graph` selects CUDA events instead.

### Current matched Warp CPU and GPU queries

One or four segments, nine Gauss points and six coordinates per segment.
Milliseconds for the whole query; ratios relative to fixed Legendre.

#### CPU inertial terms, batch 32

| Segments | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.48651 | 0.46664 (0.96×) | 0.46286 (0.95×) | 0.47370 (0.97×) |
| 4 | 2.22221 | 2.16751 (0.98×) | 2.15236 (0.97×) | 2.17074 (0.98×) |

#### GPU inertial terms, batch 32

| Segments | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.16686 | 0.18158 (1.09×) | 0.17087 (1.02×) | 0.18462 (1.11×) |
| 4 | 0.35783 | 0.39412 (1.10×) | 0.49973 (1.40×) | 0.48410 (1.35×) |

#### Native GPU cell/chain, batch 32

| Segments | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.11354 | 0.11978 (1.06×) | 0.11497 (1.01×) | 0.12818 (1.13×) |
| 4 | 0.29426 | 0.30169 (1.03×) | 0.29688 (1.01×) | 0.30959 (1.05×) |

#### Native GPU cell/chain, batch 128

| Segments | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.12484 | 0.13116 (1.05×) | 0.12637 (1.01×) | 0.13949 (1.12×) |
| 4 | 0.34435 | 0.35802 (1.04×) | 0.35329 (1.03×) | 0.36621 (1.06×) |

## JAX CUDA motion composition and basis evaluation (2026-12-10)

The current implementation addresses two measured launch bottlenecks:

- A 39-node motion sweep launched 40 CUDA graphs per four-segment inertial query.
  Associative composition of the shared body operators reduces this to one graph
  launch. The composition includes Jacobians, velocities, acceleration bias, and
  gravity; it uses analytical Lie-bracket expressions. Both fixed and general
  fields use this CUDA schedule for at most 48 velocity coordinates. CPU fixed
  bases retain cached preparation and recursive assembly; CPU general models
  retain their prior projection. Larger models retain recursive assembly.
- Dynamic row/slot loops in the fixed Legendre child of a mixed field caused
  64 device-to-host condition reads and 64 stream synchronizations per preparation
  or tip query. Static component widths and short polynomial recurrences remove
  those reads and synchronizations. Higher-order recurrences remain bounded to
  control compilation size. Basis values and abscissa derivatives share the same
  implementation, with unused derivative work eliminated by JIT.

Nsight Systems captured 20 warmed evaluations per operation. Mixed preparation
now launches one graph instead of seven. Mixed tip traversal still launches 51
instead of 56 graphs per query; removing its condition reads accounts for most
of its improvement. These API counts do not count every kernel inside graphs.
Simply unrolling the motion scan was rejected: sigmoid inertial queries became
3.13 ms with an unroll factor of eight and 62.95 ms with full unrolling.

[Raw measurements, profiles, source digests, and validation](benchmarks/gvs-jax-cuda-prefix.json)
compare the frozen parent `4bc55f128cbf415dae2142dfefb74e1c749799ed` with this implementation.
All tables below use six coordinates and nine Gauss points per segment, FP64,
500 synchronized warmed repetitions, and host core 0. Times are milliseconds
for the whole query. Native Warp kernels are outside this JAX comparison.

### Current matched JAX CPU queries, four segments

| Operation | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| --- | ---: | ---: | ---: | ---: |
| Inertial terms, one state | 0.08663 | 0.07767 (0.90×) | 0.07762 (0.90×) | 0.07708 (0.89×) |
| Inertial terms, batch 32 | 1.85065 | 1.41430 (0.76×) | 1.42099 (0.77×) | 1.42215 (0.77×) |
| Forward dynamics, one state | 0.11155 | 0.12077 (1.08×) | 0.11864 (1.06×) | 0.12049 (1.08×) |
| Forward dynamics, batch 32 | 2.42558 | 2.27109 (0.94×) | 2.27191 (0.94×) | 2.27758 (0.94×) |
| Tip pose, one state | 0.02717 | 0.02659 (0.98×) | 0.02646 (0.97×) | 0.02884 (1.06×) |

### Current matched JAX CUDA queries, four segments

| Operation | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| --- | ---: | ---: | ---: | ---: |
| Inertial terms, one state | 0.35696 | 0.33408 (0.94×) | 0.46613 (1.31×) | 0.39492 (1.11×) |
| Inertial terms, batch 32 | 0.65109 | 0.57005 (0.88×) | 0.58719 (0.90×) | 0.57453 (0.88×) |
| Forward dynamics, one state | 0.33441 | 0.74966 (2.24×) | 0.76026 (2.27×) | 0.80402 (2.40×) |
| Forward dynamics, batch 32 | 0.74620 | 0.71502 (0.96×) | 0.71808 (0.96×) | 0.88722 (1.19×) |
| Tip pose, one state | 0.29833 | 0.30962 (1.04×) | 0.31618 (1.06×) | 0.33994 (1.14×) |

### Current matched JAX CUDA queries, batch 128

| Operation | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| --- | ---: | ---: | ---: | ---: |
| Inertial terms | 1.26227 | 1.11390 (0.88×) | — | 1.12805 (0.89×) |
| Forward dynamics | 1.36710 | 1.44442 (1.06×) | — | 1.45200 (1.06×) |

Gaussian batch 128 was not measured in this sweep. At this batch size, sigmoid
forward dynamics improves only 1.2%, while its inertial query improves 17.5%.
The motion optimization therefore does not explain or eliminate all large-batch
forward-dynamics cost; material work and the solve remain outside its scope.

### Paired optimization measurements, four segments

| Field | Inertial terms before → after | Forward dynamics before → after | Tip pose before → after |
| --- | ---: | ---: | ---: |
| Fixed Legendre | 1.01341 → 0.35696 | 1.15651 → 0.33441 | 0.29731 → 0.29833 |
| Sigmoid | 0.92457 → 0.33408 | 1.24397 → 0.74966 | 0.31872 → 0.30962 |
| Gaussian | 0.85040 → 0.46613 | 1.15928 → 0.76026 | 0.31900 → 0.31618 |
| Mixed | 1.81720 → 0.39492 | 2.29981 → 0.80402 | 1.17929 → 0.33994 |

Fresh-process four-segment controls reproduce the gains but show single-state
latency variation. The two sigmoid inertial medians span 0.33408–0.44365 ms;
Gaussian spans 0.36884–0.46613 ms. Batch-32 medians are steadier. Tables use the
complete matched sweep rather than selecting each field's fastest invocation.

CPU fixed-basis batch-32 inertial latency is 1.85333 → 1.85065 ms, with all 14
saved fixed-basis CPU arrays bitwise identical. Mixed CPU tip latency improves
0.04481 → 0.02884 ms, and single-state forward dynamics improves
0.13343 → 0.12049 ms. The previous CPU inertial behavior is preserved.

Validation passed 80 selected CPU/CUDA case checks and 95 of 96 saved-array
comparisons at `rtol=3e-8, atol=3e-9`. One mixed CUDA single-state acceleration
entry exceeds that output tolerance. Its mass condition number is `1.51e10`;
normalized equation residuals before/after are `1.39e-18` and `1.07e-18`.
It is recorded separately, without widening the ordinary output tolerance.
See the [correctness report](gvs-correctness-validation.md#jax-cuda-composition-and-static-basis-evaluation).

## JAX inertial projection (2026-12-10)

General JAX inertial queries form the mass, velocity-bias, and gravity columns by
projecting weighted body quantities with their body Jacobians in one contraction.
The forward sweep already calculates these Jacobians. This removes a backward
scan of small matrix products from the general assembly. Projection is limited
to at most 48 velocity coordinates to avoid its quadratic
per-node arithmetic cost on larger chains. In that earlier measurement, larger general models and fixed-basis
models retained their existing recursive assembly; both paths share the same
body-wrench formulas.
Inverse dynamics and analytical directional rules retain the backward recurrence,
providing a separate reference for the changed assembly. Ordinary CPU forward
dynamics retains its articulated solve. Built-in ordinary mechanics needs no AD transforms.

This section supersedes the inertial timings and invocation-sensitivity findings
in the earlier cell/material sweep below. Source: `dbf028b266a9c720acb8412a0d64f9cb4376992f`.
[Raw measurements and validation](benchmarks/gvs-jax-inertial-projection.json)
include invocation controls, compiler estimates, exact commands, and test summaries.
Each table entry is one fresh-process median of 500 synchronized warmed evaluations.
All fields have six coordinates and nine Gauss points per segment; timings are
milliseconds for the entire query. Ratios are relative to fixed Legendre.

### Current JAX CPU inertial terms, batch 32

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.57076 | 0.28817 (0.50×) | 0.28866 (0.51×) | 0.29215 (0.51×) |
| 4 | 9 | 1.84922 | 1.41626 (0.77×) | 1.42294 (0.77×) | 1.42974 (0.77×) |

### Invocation controls and tradeoffs

Eight fresh processes cover relative/absolute script paths, the original output
prefix and source path, reordered queries, and an isolated four-segment query.
Their four-segment sigmoid medians span **1.40881–1.41626 ms**.
The paired original-command control measures **1.60827 → 1.41554 ms (12.0% less)**.
The historical 3.04 ms slowdown did not recur in that baseline replay, so its precise
low-level cause remains unproven. The new implementation avoids the observed
regression in these controls; this is not a guarantee against all host timing noise.

Disabling asynchronous CPU dispatch did not materially change the old query.
A diagnostic single-thread Eigen setting reduced its cost, while explicitly
expanding small products into elementwise sums made it slower. These experiments
point to the execution of many small products as an avoidable cost, but do not
identify an allocator or compiler defect. No global runtime settings are changed.
The direct projection's estimated batch FLOPs increase from 7.13 to 14.33 million
while elapsed time decreases: kernel efficiency and dependency structure matter
more here than the arithmetic count alone. These are XLA estimates, not hardware
counters; host performance-counter access was unavailable.

The paired fixed-basis four-segment batch query measures **1.85803 → 1.84922 ms**;
all saved fixed-basis CPU outputs are bitwise identical. One-segment fixed-basis
batch latency remains sensitive to invocation context despite unchanged algebra;
this sweep measured 0.56939 → 0.57076 ms, and the final control measured 0.36226 ms
with identical outputs. Compare fields within the matched table
rather than mixing timings from different sweeps.

### Larger-chain controls

At eight segments (48 coordinates), the prototype is approximately neutral:
batch-32 latency is 4.62792 → 4.69173 ms, while single-state latency is
0.18371 → 0.17887 ms. At sixteen segments (96 coordinates), unrestricted
projection regresses from 0.47823 to 0.60762 ms for one state and from
37.30468 to 43.44674 ms for batch 32. The final dispatch therefore keeps the
recursive assembly above 48 coordinates. The raw `guard-scale` results validate
that fallback against the original outputs and timings: 0.48724 ms for one state
and 37.28040 ms for batch 32. A shared 51-coordinate
inertial-reference test exercises it on CPU and CUDA. The cutoff is conservative
for these measured layouts, not an assertion of an optimal crossover on every CPU.
The primary small-model measurements use the same projection path before adding
this static guard; `guard-*` runs measure the final dispatch.

### Current JAX CPU forward dynamics, one state

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.03980 | 0.04240 (1.07×) | 0.04417 (1.11×) | 0.04852 (1.22×) |
| 4 | 9 | 0.11050 | 0.12191 (1.10×) | 0.11910 (1.08×) | 0.13535 (1.22×) |

### Current JAX CPU forward dynamics, batch 32

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.50477 | 0.49916 (0.99×) | 0.49370 (0.98×) | 0.50616 (1.00×) |
| 4 | 9 | 2.41058 | 2.28156 (0.95×) | 2.27836 (0.95×) | 2.29143 (0.95×) |

### Current JAX CPU tip pose, one state

Both paths request only the pose at a closed-over tip abscissa.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.00834 | 0.01090 (1.31×) | 0.01098 (1.32×) | 0.01906 (2.29×) |
| 4 | 9 | 0.02822 | 0.02666 (0.94×) | 0.02651 (0.94×) | 0.04473 (1.59×) |

### Current JAX CUDA controls

Four segments; synchronized host-observed latency, including launch/synchronization
cost. GPU access is asserted. Native Warp kernels retain their existing measurements.

| Operation | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| --- | ---: | ---: | ---: | ---: |
| Inertial terms, one state | 1.00552 | 0.83893 (0.83×) | 0.85458 (0.85×) | 1.76548 (1.76×) |
| Inertial terms, batch 32 | 1.14810 | 0.98424 (0.86×) | 0.99879 (0.87×) | 1.92771 (1.68×) |
| Forward dynamics, one state | 1.15028 | 1.15548 (1.00×) | 1.16056 (1.01×) | 2.30790 (2.01×) |
| Tip pose, one state | 0.29685 | 0.31792 (1.07×) | 0.31779 (1.07×) | 1.20275 (4.05×) |

## Earlier JAX CPU cell and material projection (2026-12-10)

The remaining CPU cost came from repeated segment-level execution of the same
SE(3) cell algebra, constructing a full tangent-rate matrix to use only one
matrix-vector product, and separately integrating elastic force and a damping
matrix during forward dynamics. Three changes address these costs:

- Segment-specific strain sampling still uses each field's analytical formulas.
  Magnus operators are then placed in the common coordinate layout, padded, and
  passed through one batched cell-motion calculation. Velocity columns use the
  same permutation as the motion subspace, including fixed-basis children with
  noncanonical public component order.
- General cell bias evaluates `D T(omega)[omega_rate] @ omega_rate` directly with
  sparse Lie-bracket actions. It uses the existing stable polynomial coefficients
  and tangent threshold. The transform keeps its separate exponential threshold.
  No runtime AD transform is needed for built-in parameterizations.
- Ordinary general JAX dynamics integrates
  `G.T @ (Sigma @ (strain - reference) + Upsilon @ (G @ qd_link))` in one material
  pass. It avoids constructing a generalized material damping matrix when only
  its action is needed. Public elastic/damping operators, attached passive
  elements, native Warp dispatch, and subclass overrides retain their contracts.

The fixed-basis cached path is unchanged. Analytical state rules retain their
independent full-operator reference, which is checked against the new primal.
Custom JAX fields retain their documented local differentiation fallback.

For four sigmoid segments, XLA's single-state forward-dynamics estimate drops
from 260,318 to 183,279 FLOPs (29.6%) and from 1,583,318 to 1,250,878 bytes accessed
(21.0%). Transcendental evaluations remain 1,169. These are compiler estimates,
not measured hardware counters. Local preparation falls from 186,432 to 148,245
estimated FLOPs. The raw results include single-change ablations and the combined
implementation, along with unchanged fixed-basis controls.

All comparisons use nine Gauss points and six coordinates per segment. The
current CPU tables report the median of three independent process medians,
500 synchronized warm evaluations per process; per-process extrema are retained
in the raw data. Batch latency covers all 32 states. The matched fields share
geometry, material, dimensions, and requested outputs; their configurations and
strain profiles differ.

Source: `ee0e46e3bc48571e8e47d6d54bb27b7ca57d7b75`. [Raw results and reproduction metadata](benchmarks/gvs-jax-cpu-cell-material.json) include all process medians, compiler costs, configurations, source digests, output comparisons, and test selections.

### Current JAX CPU forward dynamics, one state

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.04034 | 0.04242 (1.05×) | 0.04337 (1.08×) | 0.04793 (1.19×) |
| 4 | 9 | 0.11050 | 0.11968 (1.08×) | 0.11837 (1.07×) | 0.13438 (1.22×) |

### Current JAX CPU forward dynamics, batch 32

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.50602 | 0.49742 (0.98×) | 0.69150 (1.37×) | 0.50583 (1.00×) |
| 4 | 9 | 2.41901 | 2.27959 (0.94×) | 2.27519 (0.94×) | 2.28973 (0.95×) |

### Current JAX CPU inertial terms, batch 32

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.36441 | 0.32522 (0.89×) | 0.32568 (0.89×) | 0.32831 (0.90×) |
| 4 | 9 | 1.84831 | 3.03881 (1.64×) | 1.61049 (0.87×) | 1.63240 (0.88×) |

### Current JAX CPU tip pose, one state

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.00850 | 0.01151 (1.35×) | 0.01101 (1.30×) | 0.01560 (1.83×) |
| 4 | 9 | 0.02920 | 0.02659 (0.91×) | 0.02671 (0.91×) | 0.04559 (1.56×) |

### Repeated-process variability

The following are min–max ranges across the same three current-code processes, in milliseconds. Inertial-only batch latency is particularly variable despite identical compiler FLOP counts. These measurements do not establish a stable speedup for every inertial-only query.

| Field | Segments | Forward dynamics | Inertial terms, batch 32 | Forward dynamics, batch 32 |
| --- | ---: | ---: | ---: | ---: |
| Fixed Legendre | 1 | 0.03959–0.04071 | 0.35670–0.53671 | 0.50489–0.51081 |
| Fixed Legendre | 4 | 0.10950–0.11090 | 1.84811–1.85008 | 2.41325–2.42704 |
| Sigmoid | 1 | 0.04185–0.04331 | 0.32481–0.32571 | 0.49733–0.50102 |
| Sigmoid | 4 | 0.11925–0.12015 | 3.02899–3.04594 | 2.27873–2.28432 |
| Gaussian | 1 | 0.04314–0.04352 | 0.32535–0.32788 | 0.49783–0.69293 |
| Gaussian | 4 | 0.11824–0.11872 | 1.60824–1.61768 | 2.27318–2.28092 |
| Mixed | 1 | 0.04722–0.04836 | 0.32831–0.33011 | 0.50556–0.51040 |
| Mixed | 4 | 0.13329–0.13489 | 1.62698–1.63306 | 2.28333–2.29043 |

At that revision, the four-segment sigmoid inertial-only query showed the
following limitation (superseded by the projection controls above): the
regular sweep measures **3.04 ms**, slower than the frozen reference's **1.91–1.92
ms**. An unmodified absolute-path invocation measures **1.61 ms**, while the same
script invoked relatively measures **3.05 ms**. Collecting compiler diagnostics
also changes this latency; varying identical input allocations did not explain
it. The precise compiler/runtime cause remains unresolved. The table retains the
regular-sweep result instead of selecting the faster diagnostic result. The
forward-dynamics gain remains stable in both invocation controls.

The raw artifact retains these controls and their output comparisons. Individual
fixed-basis batch and pose queries also vary between processes despite unchanged
code. This limits conclusions from isolated microbenchmarks; it does not erase
the measured slowdown above.

### Four-segment forward-dynamics controls

This development-only comparison uses the frozen pre-optimization source at `0c73b7c5` and the current three-process median. The PR description reports current fixed-versus-dependent comparisons instead.

| Field | Before (ms) | Current (ms) | Change |
| --- | ---: | ---: | ---: |
| Fixed Legendre | 0.10951 | 0.11050 | +0.9% |
| Sigmoid | 0.16495 | 0.11968 | -27.4% |
| Gaussian | 0.16426 | 0.11837 | -27.9% |
| Mixed | 0.18916 | 0.13438 | -29.0% |

### Current JAX CUDA controls

Four segments, nine points per segment, and six coordinates per segment; one process and 500 synchronized warm evaluations per query. GPU access is asserted explicitly. These include launch and synchronization overhead and retain the previously documented process-to-process latency variability. Native Warp kernels and their existing measurements are unchanged.

| Operation | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| --- | ---: | ---: | ---: | ---: |
| Inertial terms, one state | 1.00710 | 1.08841 (1.08×) | 1.09920 (1.09×) | 1.84370 (1.83×) |
| Inertial terms, batch 32 | 1.14683 | 1.25284 (1.09×) | 1.14517 (1.00×) | 1.91931 (1.67×) |
| Forward dynamics, one state | 1.15548 | 1.47115 (1.27×) | 1.56932 (1.36×) | 2.56778 (2.22×) |
| Tip pose, one state | 0.29723 | 0.31520 (1.06×) | 0.31833 (1.07×) | 1.18733 (3.99×) |

All 398 saved-array comparisons passed at `rtol=3e-8, atol=3e-9`; fixed-basis CPU arrays are bitwise identical to the frozen source. The [correctness report](gvs-correctness-validation.md#jax-cell-and-material-projection) records independent references and CPU/CUDA derivatives.


The mixed model has a mass-matrix condition number of `1.51e10`. Its CPU/CUDA
acceleration difference is `3.7e-8` relative and predates this optimization:
current and frozen CUDA accelerations are bitwise identical. Both solve backward
errors are below `6e-18`. That CUDA solve is therefore validated against the
frozen CUDA output at the original `rtol=3e-8, atol=3e-9`, while other current CUDA
outputs are compared against current CPU outputs at the same tolerances. CPU
optimization and diagnostic outputs use the frozen CPU reference. No comparison
tolerance was loosened.

## CUDA strain derivative reuse (2026-12-10)

Cell-column projection still reevaluated strain profiles independently for each
coordinate and each Magnus node. At four segments, nine Gauss points, six
coordinates per segment, and batch 256, the sigmoid stage measurements were
0.04084 ms for preparation, 0.05858 ms for projection, and 0.31011 ms for the
common chain calculation. The latter is shared with fixed-basis execution;
repeated profile work contributes to the remaining parameterization gap.

Preparation now retains the three analytical scalar coordinate derivatives of
each term at both Magnus nodes. Projection reconstructs both strain-Jacobian
columns together, loads spatial weights once, and skips terms whose coordinate
indices do not match the column. Matching indices accumulate independently, so
aliased coordinates remain supported. These are current-state derivatives,
rebuilt on every evaluation and graph replay. Ordinary dynamics uses explicit
formulas; it introduces no runtime automatic differentiation.

The scalar motion formulas, cell geometry, reference-strain handling, and tangent
projection are shared with the existing CPU and recorded paths. CUDA uses the
two preparation/projection kernels whenever the caller supplies both workspaces.
Calls without the caches retain the shared-memory fallback. Fixed-basis kernels,
launch selection, and their precomputed sparse basis arrays are unchanged.

The existing projection cache uses 336 bytes per cell. The new derivative cache
adds 48 bytes per term per cell: total 432 bytes for the two-term sigmoid/Gaussian
benchmarks and 528 bytes for the four-term mixed benchmark. At 5,120 cells those
amount to 2.11 and 2.58 MiB. JAX owns both buffers as temporary FFI outputs; CPU
uses zero-sized buffers, and fixed-basis models request neither buffer.

Changing the common chain block size did not help: 32/64/128 threads took
0.31127/0.31015/0.31004 ms in the 256-state sigmoid case; 256 threads increased
that to 0.58130 ms. The chain implementation and its default block size are
therefore retained. Hardware counters were unavailable in this environment;
these findings use CUDA-event timings and controlled code variants, not a
measurement of achieved occupancy.

[Raw timings, numerical checks, and reproduction scripts](benchmarks/gvs-cuda-strain-derivative-reuse.json)
record the paired controls against `b9e28ca7`. Native timings below cover the
entire batch and exclude state gathering, fixed-joint preparation, JAX dispatch,
transfers, material forces, and the acceleration solve. They are not complete
forward-dynamics timings. All comparisons use matching geometry, material,
precision, segment count, quadrature count, and coordinate count; different
parameterizations use different coordinate values and need not represent the
same strain field or approximation error.

Source: `a34728e8`. Measurements use medians of 500 warmed evaluations.

### Paired native CUDA controls

Four segments, nine Gauss points, and six coordinates per segment:

| Field | Batch | Cell before → current (ms) | Cell/chain before → current (ms) | Cell/chain reduction |
| --- | ---: | ---: | ---: | ---: |
| Sigmoid | 32 | 0.05609 → 0.04959 | 0.30799 → 0.30155 | 2.1% |
| Sigmoid | 128 | 0.06899 → 0.05563 | 0.37021 → 0.35672 | 3.6% |
| Sigmoid | 256 | 0.09956 → 0.07232 | 0.40963 → 0.38239 | 6.7% |
| Gaussian | 32 | 0.04744 → 0.04478 | 0.29938 → 0.29674 | 0.9% |
| Gaussian | 128 | 0.05696 → 0.05077 | 0.35812 → 0.35191 | 1.7% |
| Gaussian | 256 | 0.08072 → 0.06775 | 0.39231 → 0.37936 | 3.3% |
| Mixed | 32 | 0.06494 → 0.05808 | 0.31681 → 0.31005 | 2.1% |
| Mixed | 128 | 0.07867 → 0.06490 | 0.38141 → 0.36610 | 4.0% |
| Mixed | 256 | 0.11242 → 0.08614 | 0.42411 → 0.39780 | 6.2% |

Fixed-basis controls change by -0.02% to +0.02%; their
saved mechanical outputs agree exactly. Across the configuration-dependent
sweep, runtime changes range from -8.12% to -0.88%.

### Current matched native CUDA comparison, batch 32

Times are milliseconds for the whole batch; ratios are relative to fixed Legendre.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.11370 | 0.11992 (1.05×) | 0.11508 (1.01×) | 0.12824 (1.13×) |
| 4 | 9 | 0.29540 | 0.30155 (1.02×) | 0.29674 (1.00×) | 0.31005 (1.05×) |

### Current matched native CUDA comparison, batch 128

Times are milliseconds for the whole batch; ratios are relative to fixed Legendre.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.12526 | 0.13121 (1.05×) | 0.12639 (1.01×) | 0.13960 (1.11×) |
| 4 | 9 | 0.34457 | 0.35672 (1.04×) | 0.35191 (1.02×) | 0.36610 (1.06×) |

### Current matched native CUDA comparison, batch 256

Times are milliseconds for the whole batch; ratios are relative to fixed Legendre.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.12511 | 0.13131 (1.05×) | 0.12648 (1.01×) | 0.13970 (1.12×) |
| 4 | 9 | 0.35488 | 0.38239 (1.08×) | 0.37936 (1.07×) | 0.39780 (1.12×) |

### Current public Warp controls

CPU inertial terms, batch 32 (milliseconds):

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.47908 | 0.74218 (1.55×) | 0.72867 (1.52×) | 0.73491 (1.53×) |
| 4 | 9 | 2.22461 | 3.24573 (1.46×) | 3.16395 (1.42×) | 3.23562 (1.45×) |

Against the frozen baseline, fixed-basis CPU medians change by −1.18% to +0.02%.
Configuration-dependent single-state queries increase by 0.43–2.26%; their batch-32
queries change by −0.91% to +0.08%. The raw artifact preserves these small CPU
changes alongside the GPU measurements.

CUDA inertial terms, batch 32, including synchronized JAX dispatch (milliseconds):

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.17069 | 0.17512 (1.03×) | 0.17055 (1.00×) | 0.18599 (1.09×) |
| 4 | 9 | 0.49825 | 0.49831 (1.00×) | 0.48507 (0.97×) | 0.50987 (1.02×) |

These public CUDA measurements include allocation, dispatch, and synchronization.
The raw artifact retains paired one-state and batch-32 controls and two repeat
sweeps with reversed revision order. Repeated fixed-basis and sigmoid measurements
overlap between revisions; these host-visible latencies vary more across processes than native
CUDA-event measurements, so no end-to-end CUDA latency gain is claimed.

Reproduce the native current measurements with the benchmark command below,
using nine quadrature points and batches 1/32/128/256. The raw artifact embeds
`replay.py` and the orchestration script for paired baseline controls using the
inputs recorded by `gvs-cuda-large-batch.json`.

## CUDA preparation at larger batches (2026-12-10)

This section records the implementation at `f18b299f`; the current derivative-reuse
implementation and measurements are above.

The 128-state slowdown came from the fused preparation/projection schedule.
Its register allocation covers both stages for every thread, while preparation
runs on only four of each block's 32 lanes. At four segments and nine Gauss points,
increasing the batch from 32 to 128 increases the cell count from 1,280 to 5,120;
the previous cell time rose from about 0.056 to 0.108 ms. The unchanged chain work
also limits the improvement visible in a full cell/chain measurement.

Controlled variants separate the effects. Compacting the shared state reduced
local-memory use from 480 to 64 bytes per thread but barely changed the large-batch
time. Register caps increased spilling and were slower. Four column lanes per
cell improved throughput at larger sizes but penalized small queries. Separate
preparation and projection kernels with 32-thread blocks gave the best measured
large-batch result. Nsight Compute hardware counters were unavailable
(`ERR_NVGPUCTRPERM`), so these conclusions use CUDA-event timings, compiled resource
reports, and controlled variants; achieved occupancy was not measured.

The retained implementation uses the shared-memory kernel for small CUDA workloads.
With a caller-owned cache and at least **16 cells per device multiprocessor**, it
prepares each cell once, writes its velocity and bias, and then projects all columns
in a second launch. The two kernels use 192 and 148 registers per thread,
respectively. The preparation and tangent formulas remain shared with CPU and
recorded execution; the fixed-basis kernels and their launch path are unchanged.

The temporary record contains only the strain values, Magnus twist, projection
coefficients, translation, and cell geometry: 42 doubles, or **336 bytes per cell**.
JAX owns this buffer as an FFI output and discards it after projection. GPU calls
reserve it even when the dispatcher chooses the small-workload kernel; CPU calls
use a zero-sized buffer, and fixed-basis models do not request it. At 5,120 cells
the buffer occupies 1.64 MiB. Native callers can provide the same buffer explicitly.
Every evaluation and graph replay rebuilds its contents from the current inputs.

[Raw measurements, controls, and exploratory variants](benchmarks/gvs-cuda-large-batch.json)
record the source fingerprints, environment, input states, resource reports, and
numerical checks. The dispatch threshold was selected from a sweep around the
crossover and uses total cells and device size, not a hard-coded state batch size.
All timings below exclude JAX dispatch, state gathering, material forces, and the
acceleration solve; they are native cell/chain times, not complete forward dynamics.

### Paired CUDA controls

The frozen baseline is `39d1bfb1`; current code is `f18b299f`. Both revisions
replay identical inputs for four segments, nine Gauss points, and six coordinates
per segment. Times are milliseconds for the entire batch.

| Field | Batch | Cell before → current | Cell/chain before → current | Runtime reduction |
| --- | ---: | ---: | ---: | ---: |
| Sigmoid | 128 | 0.10801 → 0.06894 | 0.40932 → 0.37058 | 9.5% |
| Sigmoid | 256 | 0.21143 → 0.09925 | 0.52313 → 0.41023 | 21.6% |
| Gaussian | 128 | 0.08870 → 0.05696 | 0.39130 → 0.35853 | 8.4% |
| Gaussian | 256 | 0.17565 → 0.08000 | 0.48735 → 0.39098 | 19.8% |
| Mixed | 128 | 0.11983 → 0.07825 | 0.42242 → 0.38018 | 10.0% |
| Mixed | 256 | 0.23595 → 0.11163 | 0.54764 → 0.42248 | 22.9% |

Fixed-basis native controls change by -0.07% to +0.36%; saved mechanical
outputs are bitwise identical. Configuration-dependent one-state and 32-state
controls retain their earlier schedule and change by less than 0.3%. All five
cell outputs agree with the frozen baseline within `rtol=3e-8, atol=3e-9`;
saved mechanical outputs also agree for every paired replay.

Source: `f18b299f`. All rows below use six coordinates per segment, matching
geometry and physical material. Times are milliseconds for the entire batch.
Parentheses give the runtime divided by fixed Legendre. Matching dimensions
does not imply equal strain or approximation error.

### Matched native CUDA comparison at `f18b299f`, batch 32

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.08497 | 0.09766 (1.15×) | 0.08896 (1.05×) | 0.10740 (1.26×) |
| 4 | 5 | 0.19233 | 0.20503 (1.07×) | 0.19653 (1.02×) | 0.21440 (1.11×) |
| 1 | 9 | 0.11374 | 0.12644 (1.11×) | 0.11815 (1.04×) | 0.13499 (1.19×) |
| 4 | 9 | 0.29653 | 0.30800 (1.04×) | 0.29930 (1.01×) | 0.31685 (1.07×) |

### Matched native CUDA comparison at `f18b299f`, batch 128

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.09095 | 0.10356 (1.14×) | 0.09505 (1.05×) | 0.11296 (1.24×) |
| 4 | 5 | 0.22240 | 0.23898 (1.07×) | 0.22925 (1.03×) | 0.24875 (1.12×) |
| 1 | 9 | 0.12516 | 0.13744 (1.10×) | 0.12899 (1.03×) | 0.14625 (1.17×) |
| 4 | 9 | 0.34456 | 0.37058 (1.08×) | 0.35853 (1.04×) | 0.38018 (1.10×) |

### Matched native CUDA comparison at `f18b299f`, batch 256

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.09142 | 0.10401 (1.14×) | 0.09536 (1.04×) | 0.11333 (1.24×) |
| 4 | 5 | 0.22677 | 0.25771 (1.14×) | 0.24449 (1.08×) | 0.26702 (1.18×) |
| 1 | 9 | 0.12521 | 0.14224 (1.14×) | 0.13202 (1.05×) | 0.15096 (1.21×) |
| 4 | 9 | 0.35564 | 0.41023 (1.15×) | 0.39098 (1.10×) | 0.42248 (1.19×) |

### Warp CPU control at `f18b299f`

The fresh CPU sweep uses nine Gauss points and six coordinates per segment.
Batch-32 inertial-term times (milliseconds) are:

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.48014 | 0.74658 (1.55×) | 0.73317 (1.53×) | 0.74353 (1.55×) |
| 4 | 9 | 2.21993 | 3.25429 (1.47×) | 3.19133 (1.44×) | 3.25378 (1.47×) |

Against the frozen baseline, fixed-basis CPU query medians change by −2.0%
to −0.2%. Configuration-dependent batch-32 medians also improve slightly.
Single-state query variation is small; the raw artifact records every timing
and saved-output comparison. Pure JAX functions are unchanged by this CUDA work.

Reproduce each current native sweep with:

```bash
JAX_PLATFORMS=cuda WARP_CACHE_PATH=/tmp/soromox-warp-bench taskset -c 0 \
  python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-cuda-sigmoid \
  --canonical-material --warp --strain sigmoid --linear-order 2 \
  --quadrature-points 9 --segments 1 4 --repetitions 500 --skip-derivatives \
  --queries warp_terms --native-graph --native-cell-profile \
  --native-batch-sizes 1 32 128 256
```

Repeat for `linear`, `gaussian`, and `mixed`, and with five Gauss points.
The raw artifact embeds the input-dump and baseline-replay scripts used for
paired controls; the baseline source is `39d1bfb1`. The dispatch crossover was
measured on this GPU; other architectures and much wider coordinate layouts
may have different crossover points.

## Earlier shared CUDA cell preparation (2026-12-10)

This section records the earlier shared-memory implementation; the current
large-batch schedule and measurements are above.

Source: `f81d820e`. [Raw measurements and controls](benchmarks/gvs-cuda-cell-reuse.json).

Configuration-dependent ordinary CUDA dynamics now prepares four cells per block,
then projects each cell's columns with eight lanes. Preparation includes strain
samples, their first and second time derivatives, and the SE(3) cell state.
A collective register-to-shared-memory copy makes these values available to the
column lanes. Each lane then evaluates and projects its strain Jacobian column.
Columns beyond eight use a strided loop. The final partial block
participates in the collective copy without accessing invalid cells.

The cache lives within one kernel launch. There are no extra kernel launches,
heap allocations, retained state buffers, or host reads. CPU and fixed-basis
kernels are unchanged. Recorded differentiation keeps its existing column-parallel
execution and calls the same preparation and projection formulas.

The benchmark runner can time cell kernels separately and compare the retained
kernel against the per-column preparation reference. Each CUDA graph contains
20 evaluations; 500 replays per strategy are interleaved, reversing strategy order
on alternating repetitions. Final mechanical terms are checked against JAX, and
all five cell outputs are checked across strategies. These are native cell/chain
measurements, excluding state gathering, material forces, the acceleration solve,
and JAX dispatch. They do not measure end-to-end forward dynamics.

For four segments, nine Gauss points per segment, six coordinates per segment,
and batch size 32, the measurements are below (milliseconds):

| Parameterization | Cell kernel, repeated → shared | Cell/chain, repeated → shared |
| --- | ---: | ---: |
| Sigmoid | 0.11036 → 0.05629 (-49.0%) | 0.36156 → 0.30751 (-14.9%) |
| Gaussian | 0.09132 → 0.04754 (-47.9%) | 0.34251 → 0.29866 (-12.8%) |
| Mixed | 0.12095 → 0.06505 (-46.2%) | 0.37256 → 0.31670 (-15.0%) |

Single-segment, single-state cell/chain times change by −1.4% to +0.3%. At four
segments, nine points, and batch 128, the gain is only 0.5–0.7%; at five points
and the same batch size it is 10.7–13.1%. The largest measured regression across
the configuration-dependent sweep is 0.3%.

The exploratory layout sweep tested 4/8/16/32 cells per block with four or eight
column lanes. Four cells with eight lanes performed best or close to best in the
1- and 32-state measurements. Four lanes improved the largest exploratory case
but increased time at smaller batches; the retained implementation uses one
layout. CUDA resource inspection reports 255 registers and 480 local-memory bytes
per thread for the shared kernel, compared with 236 registers and 64 bytes for
the column reference. Reducing this resource use remains an optimization target.

The fresh fixed-basis control against `a0861c80` changes native cell/chain time by
less than 0.1% across both segment counts and all three batch sizes. Its saved
outputs are bitwise identical. The fixed kernels also retain their original
compiled module identities.

### Matched native CUDA comparison at `f81d820e`, batch 32

All rows use six coordinates per segment and the same geometry, physical material,
precision, segment count, and quadrature count. Parentheses are ratios to fixed
Legendre; matching dimensions does not imply equal strain or approximation error.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.08466 | 0.09740 (1.15×) | 0.08897 (1.05×) | 0.10688 (1.26×) |
| 4 | 5 | 0.19281 | 0.20539 (1.07×) | 0.19644 (1.02×) | 0.21435 (1.11×) |
| 1 | 9 | 0.11374 | 0.12614 (1.11×) | 0.11784 (1.04×) | 0.13474 (1.18×) |
| 4 | 9 | 0.29514 | 0.30751 (1.04×) | 0.29866 (1.01×) | 0.31670 (1.07×) |

Reproduce the paired CUDA measurements with:

```bash
JAX_PLATFORMS=cuda WARP_CACHE_PATH=/tmp/soromox-warp-bench taskset -c 0 \
  python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-cuda-sigmoid \
  --canonical-material --warp --strain sigmoid --linear-order 2 \
  --quadrature-points 9 --segments 1 4 --repetitions 500 --skip-derivatives \
  --queries jax_terms --native-graph --native-cell-profile \
  --native-column-reference --native-batch-sizes 1 32 128
```

Repeat for `linear`, `gaussian`, and `mixed`, and with five Gauss points. Fixed
Legendre order 2 and the other fields all have six coordinates per segment.
The fixed-basis reference control launches the same unchanged fixed kernel.

## Analytical strain motion and shared cell preparation (2026-12-10)

Source: `521b9499`. [Raw measurements and numerical comparisons](benchmarks/gvs-analytical-motion.json)
record the baseline source, optimized source fingerprints, inputs, environment,
compiler estimates, and supplemental CUDA controls. The CPU and JAX tables below were
measured from this implementation; the CUDA sharing section above records newer
native CUDA measurements. This sweep uses **nine Gauss points per
segment**; older five-point measurements remain archived in subsequent sections.

Configuration-dependent built-in dynamics uses explicit strain Jacobians, velocities,
and contracted acceleration biases. General cell preparation does not invoke AD
transforms to obtain these quantities or assemble a Jacobian-rate matrix. Magnus brackets act directly on
vectors and Jacobian columns, avoiding dense 6-by-6 adjoint products. Custom fields
retain the local AD fallback. The fixed-basis preparation function is unchanged.
Warp shares preparation and column-projection helpers: CPU prepares each cell once;
CUDA and recorded differentiation retain column parallelism. Serializing columns
on CUDA was slower and is not used in the retained implementation.

For four segments, the fresh CPU comparison is below (milliseconds, baseline →
retained implementation). These comparisons document this optimization; the PR
body presents only the current matched-layout tables and the PR-base comparison.

| Parameterization | JAX forward dynamics | JAX inertial terms, batch 32 | Warp CPU inertial terms, batch 32 |
| --- | ---: | ---: | ---: |
| Sigmoid | 0.20432 → 0.16514 (-19.2%) | 2.98947 → 1.96446 (-34.3%) | 4.14146 → 3.34128 (-19.3%) |
| Gaussian | 0.20964 → 0.16591 (-20.9%) | 3.00906 → 1.95531 (-35.0%) | 4.01502 → 3.25017 (-19.0%) |
| Mixed | 0.22362 → 0.18319 (-18.1%) | 2.92922 → 1.97425 (-32.6%) | 4.19742 → 3.33954 (-20.4%) |

For the four-segment sigmoid case, preparation decreased from 0.10268 to 0.06932 ms.
Compiler-estimated preparation FLOPs decreased from 302,012 to 186,432, and estimated
bytes accessed from 1,607,064 to 1,079,848. These are compiler estimates, not hardware
counters. Fixed-basis CPU controls changed by −1.1% to +1.9%; native CUDA cell/chain
controls stayed within 0.3%. Fixed CPU saved outputs are bitwise identical; the
largest fixed CUDA output difference was 2.84e-14.

The complete sweep passed 88 saved-output comparisons with `rtol=3e-8`, `atol=3e-9`.
Forward-dynamics solves can amplify roundoff in these shape coordinates; no
bitwise equivalence is claimed for configuration-dependent acceleration outputs.
The [correctness report](gvs-correctness-validation.md#analytical-strain-motion-and-shared-cell-preparation)
records 76 shared CPU/CUDA case/device checks, including independent references,
physical identities, output gradients, and recorded native differentiation.

### Matched comparisons at `521b9499`

Every row has identical segment and quadrature counts, six coordinates per segment,
geometry, physical material, precision, and batch size. Fixed Legendre uses order 2
in both bending components; sigmoid/Gaussian use three coordinates per component;
mixed combines order-2 Legendre `kappa_y` and sigmoid `kappa_z`. States differ between
parameterizations: these compare equal computational dimensions, not equal strain
or approximation accuracy. Times are milliseconds for the entire query/batch;
parentheses give the ratio to fixed Legendre (larger means slower).

Inertial terms return mass, velocity bias, and gravity. Forward dynamics also includes
material forces and the solve. Both tip-pose paths are value-only queries with the
tip abscissa closed over; neither requests strain derivatives. Native CUDA graph
times exclude gathering, JAX dispatch/transfers, material projection, and the solve.
JAX CUDA times include launch/synchronization overhead. Compare fields within each
table; native graph timings are not an end-to-end backend speedup comparison.

### JAX CPU forward dynamics, one state

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.04026 | 0.04573 (1.14×) | 0.04669 (1.16×) | 0.05369 (1.33×) |
| 4 | 9 | 0.11211 | 0.16514 (1.47×) | 0.16591 (1.48×) | 0.18319 (1.63×) |

### JAX CPU inertial terms, batch 32

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.57303 | 0.38140 (0.67×) | 0.38199 (0.67×) | 0.62079 (1.08×) |
| 4 | 9 | 1.87382 | 1.96446 (1.05×) | 1.95531 (1.04×) | 1.97425 (1.05×) |

### JAX CPU tip pose, one state

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.00832 | 0.01122 (1.35×) | 0.01108 (1.33×) | 0.01588 (1.91×) |
| 4 | 9 | 0.02796 | 0.02658 (0.95×) | 0.02624 (0.94×) | 0.04530 (1.62×) |

### Warp CPU inertial terms, batch 32

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.48591 | 0.76630 (1.58×) | 0.75099 (1.55×) | 0.76321 (1.57×) |
| 4 | 9 | 2.24668 | 3.34128 (1.49×) | 3.25017 (1.45×) | 3.33954 (1.49×) |

### Native Warp CUDA cell/chain

The current matched CUDA measurements are in the
[shared preparation section above](#earlier-shared-cuda-cell-preparation-2026-12-10).

### JAX CUDA, four segments and nine Gauss points

| Operation | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| --- | ---: | ---: | ---: | ---: |
| Inertial terms, one state | 1.01259 | 1.25062 (1.24×) | 1.28430 (1.27×) | 2.14919 (2.12×) |
| Inertial terms, batch 32 | 1.14654 | 1.28160 (1.12×) | 1.30722 (1.14×) | 2.34214 (2.04×) |
| Forward dynamics, one state | 1.14918 | 1.66099 (1.45×) | 1.65881 (1.44×) | 2.79783 (2.43×) |
| Tip pose, one state | 0.42117 | 0.43458 (1.03×) | 0.32510 (0.77×) | 1.17809 (2.80×) |

Synchronized JAX CUDA latencies vary across fresh processes even when the fixed
code and compiler operation counts are unchanged. The single-segment fixed inertial
query measured 0.33458 ms in the baseline sweep and 0.42745 ms in the final sweep.
Two additional pairs with identical single-query commands measured baseline
0.34453/0.33535 ms and optimized 0.41291/0.33385 ms. The apparent increase did not
reproduce consistently. All raw runs are retained; small JAX CUDA timing changes
should not be interpreted as isolated arithmetic speedups/regressions. The native
CUDA graph measurements are more stable. In the archived analytical-motion
sweep, configuration-dependent graph times stayed within 0.4% of their baseline
values; current CUDA sharing results are reported above.

Reproduce a current CPU row with:

```bash
JAX_PLATFORMS=cpu WARP_CACHE_PATH=/tmp/soromox-warp-bench taskset -c 0 \
  python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-current-sigmoid \
  --canonical-material --warp --profile --strain sigmoid --linear-order 2 \
  --quadrature-points 9 --segments 1 4 --repetitions 500 --skip-derivatives \
  --queries pose prepare dynamics jax_terms jax_terms_batch32 warp_terms warp_batch32
```

For CUDA use `JAX_PLATFORMS=cuda`, select `pose prepare dynamics jax_terms
jax_terms_batch32`, and add `--native-graph`. Repeat with `linear`, `gaussian`, and
`mixed`. To reproduce the baseline, use `PYTHONPATH` pointing at its `src` directory.

## Runtime-abscissa CPU follow-up

The final implementation (`472746e7`, building on `99c87649` and `d3ab4411`)
moves the exact-tip fast path around the entire partial-link calculation for
single-segment CPU models and accelerator models. The preceding implementation
reused the final cell's basis samples, but still performed cell lookup, masked
composition, a new Magnus twist, and a repeated SE(3) exponential. The shortcut
composes the complete-cell transforms already available at an exact tip.

Multi-segment CPU models retain the preceding partial-link path with cached tip
basis samples: the extra complete-link branch made some constant-tip executables
slower, so the final selector avoids that tradeoff. Selection is static at trace
time and adds no per-query dispatch cost. Both paths use the same discretization
and exact endpoint recognition, with no tolerance band around the tip.

The custom JVP differentiates the moving partial-cell calculation,
including its quadrature-point motion, geometry, and configuration. This retains
first, reverse, mixed, and second derivatives. Even a configuration-only first
derivative must retain its abscissa dependence for subsequent mixed derivatives;
differentiating just the complete-link tip branch would lose that dependence.
Derivative evaluations reuse the reference primal they already compute, avoiding
a second cached-value calculation in the differentiated chain. The existing
fixed-basis traversal calls the shared `_kinematics.py` helper.

Initial ablations changed the small cell lookup and specialized the basis
fallback; neither consistently improved CPU runtime-tip latency. They were not
retained. Reusing only the final cell exponential also left most of the lookup
and composition overhead. The retained shortcut skips the whole partial-link
value calculation where enabled, verified by a runtime callback in the shared tests.

The final comparison uses `3d0fcea5` as its baseline, FP64, Legendre order 2 in
both bending components, six coordinates per segment, 1/4 segments, and 5/9
Gauss points. Each run contains 500 warmed synchronized evaluations and runs
sequentially on host core 0. The abscissa is passed at runtime for the tip,
interior point (`0.73 * length`), and directional products below. The 32-point
control passes different abscissae spanning `0.03 * length` through the tip.
The earlier closed-over-tip query is also retained in the raw artifact. CPU
results use the final selector at `472746e7`. CUDA timings use `d3ab4411`; all
five functions in its selected CUDA computation have identical normalized syntax
trees after the later function/decorator rename. Final CUDA correctness tests
run at `472746e7`. Each raw run records its source revision.

| Device | Segments | Gauss points/segment | Runtime tip before → after (ms) | Change | Runtime interior before → after (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 1 | 5 | 0.01481 → 0.01244 | -16.0% | 0.01346 → 0.01298 |
| CPU | 4 | 5 | 0.03627 → 0.03527 | -2.8% | 0.03330 → 0.03452 |
| CPU | 1 | 9 | 0.01564 → 0.01305 | -16.6% | 0.01618 → 0.01576 |
| CPU | 4 | 9 | 0.03719 → 0.03653 | -1.8% | 0.03329 → 0.03504 |
| CUDA | 1 | 5 | 0.13641 → 0.10243 | -24.9% | 0.42158 → 0.43127 |
| CUDA | 4 | 5 | 0.34835 → 0.32432 | -6.9% | 0.61219 → 0.61808 |
| CUDA | 1 | 9 | 0.16178 → 0.12035 | -25.6% | 0.44526 → 0.45176 |
| CUDA | 4 | 9 | 0.44855 → 0.40521 | -9.7% | 0.67465 → 0.68429 |

| Device | Segments | Gauss points/segment | Runtime configuration JVP before → after (ms) | Runtime abscissa JVP before → after (ms) | 32 runtime abscissae before → after (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 1 | 5 | 0.03678 → 0.02769 | 0.01958 → 0.01973 | 0.08312 → 0.08328 |
| CPU | 4 | 5 | 0.06463 → 0.06149 | 0.04455 → 0.04568 | 0.10136 → 0.09977 |
| CPU | 1 | 9 | 0.03018 → 0.03475 | 0.02519 → 0.02116 | 0.08536 → 0.08780 |
| CPU | 4 | 9 | 0.07330 → 0.07437 | 0.05038 → 0.05061 | 0.11078 → 0.11062 |
| CUDA | 1 | 5 | 0.20037 → 0.20460 | 0.16907 → 0.17333 | 1.86546 → 1.87767 |
| CUDA | 4 | 5 | 0.58831 → 0.59036 | 0.45980 → 0.45514 | 2.51872 → 2.52463 |
| CUDA | 1 | 9 | 0.23235 → 0.23784 | 0.19716 → 0.20056 | 1.92247 → 2.08453 |
| CUDA | 4 | 9 | 0.69171 → 0.69006 | 0.55758 → 0.54987 | 2.80239 → 2.78774 |

Single-segment CPU runtime tips are **16.0–16.6% faster** in the main sweep.
The nine-point repeat improves from **13.87 to 10.82 µs** (22.0%). A fresh run of
`39547a56`, before tip caching was introduced, measures **13.37 µs** for that
query; the final main/repeat values are **13.05/10.82 µs**, recovering the earlier
runtime-abscissa regression. Multi-segment CPU queries retain the preceding
algorithm; their main/repeat runtime-tip changes stay within about ±3%.

The final CPU compiler FLOP estimates match the baseline for all eight measured
runtime configuration/abscissa JVP layouts. Latencies still vary between runs:
the one-segment/nine-point configuration JVP is 30.18 → 34.75 µs in the main
sweep, but 29.71 → 29.22 µs in the repeat. Its abscissa JVP improves from
25.19 → 21.16 µs and 25.10 → 20.71 µs respectively. The report does not claim
a uniform derivative speedup. CPU interior controls vary from −3.5% to +5.3%;
the 32-abscissa controls vary from −1.6% to +2.9%.

CUDA runtime tips improve by **6.9–25.6%**. The controls expose the tradeoffs:
the one-segment/nine-point CUDA 32-abscissa query is 8.4% slower, while the other
CUDA batch controls stay within 1%. Under `vmap`, a conditional can evaluate
both branches, so a scalar exact-tip shortcut does not guarantee a batch speedup.

All **120 saved-output comparisons passed**, with maximum absolute difference
`4.44e-16`. These cover before/after values and directional products, final CPU
versus CUDA outputs, repeat runs, and the pre-cache pose baseline. The final
selection passed **35 shared case/device checks** without skips: 12 targeted
cases on CPU, the same 12 on CUDA, and 11 existing CPU regressions. Both ordinary
pose values and values returned during differentiation are compared against the
general resampled reference, including first/reverse/mixed/second derivatives.

The [raw artifact](benchmarks/gvs-runtime-abscissa.json) records revisions,
settings, timings, compiler estimates, output summaries, and comparisons.
Reproduce a run with:

```bash
JAX_PLATFORMS=cpu WARP_CACHE_PATH=/tmp/soromox-warp-bench taskset -c 0 \
  python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-runtime \
  --canonical-material --profile --segments 1 4 --linear-order 2 \
  --quadrature-points 9 --skip-derivatives \
  --queries pose pose_dynamic_s pose_dynamic_s_interior pose_dynamic_s_batch32 \
  pose_dynamic_s_q_jvp pose_dynamic_s_s_jvp pose_s_jvp
```

Use `JAX_PLATFORMS=cuda` for CUDA and `PYTHONPATH` pointing to the baseline's
`src` directory for before/after comparisons. The historical tables below retain
their original revisions; the matched fixed-basis pose columns retain the preceding cached-sample phase.

## Cached fixed-basis tip queries

The follow-up in `f9d59e09` and `128c95c2` reuses the final real cell's cached `B_Z1` and `B_Z2`
values for an exact segment or whole-robot tip. Interior queries continue to
resample. The width and Magnus formula remain differentiable in the query
abscissa. A sampling JVP supplies `dB/ds_normalized` from the existing basis
kernels, including movement of both Magnus sampling points. Consequently, the
cache does not make the abscissa derivative zero, and mixed/higher derivatives
follow the same discretized pose as a resampled query.

Endpoint widths use endpoint-relative arithmetic and strict clipping. At an
endpoint, the chosen abscissa derivative is the limit from inside the backbone;
ordinary `clip` could previously halve it or lose it through rounding. Both the
sum-of-lengths and cumulative-endpoint representations of the robot tip are
recognized, without treating nearby interior points as tips. Moving-length
queries and rotational scaling remain differentiable.

The fixed-basis families and orders are static. Derivative assembly uses only the
active components and their known widths, avoiding padded row/column loops.
Using the basis-derivative kernels
also avoids transposing the legacy polynomial evaluators' dynamically bounded
loops, so reverse and second abscissa derivatives work for all six families.
This cache derivative rule applies in both public derivative modes.

The benchmark below compares `39547a56` with this follow-up: FP64, Legendre order 2
in both bending components, six coordinates per segment, 1/4 segments, 5/9 Gauss
points, 500 warmed synchronized calls, sequentially on core 0. `pose` closes over
the tip abscissa; `pose_dynamic_s` passes it as a runtime input. Configuration JVPs,
abscissa JVPs, and an interior query at `0.73 * model.length` are measured too.
The older abscissa JVP is not an equality reference at the endpoint because its
clipping convention was incorrect; independent derivative checks validate the
new result.

| Device | Segments | Gauss points/segment | Tip pose before → after (ms) | Speedup | Runtime-abscissa tip before → after (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 1 | 5 | 0.01873 → 0.00999 | 1.88× | 0.01440 → 0.01454 |
| CPU | 4 | 5 | 0.02615 → 0.02102 | 1.24× | 0.03449 → 0.03518 |
| CPU | 1 | 9 | 0.01947 → 0.01083 | 1.80× | 0.01317 → 0.01526 |
| CPU | 4 | 9 | 0.02927 → 0.02917 | 1.00× | 0.03776 → 0.03687 |
| CUDA | 1 | 5 | 0.39851 → 0.09117 | 4.37× | 0.40726 → 0.13692 |
| CUDA | 4 | 5 | 0.55550 → 0.24559 | 2.26× | 0.63411 → 0.34843 |
| CUDA | 1 | 9 | 0.41920 → 0.10944 | 3.83× | 0.43083 → 0.16250 |
| CUDA | 4 | 9 | 0.66226 → 0.32646 | 2.03× | 0.74954 → 0.44169 |

Derivative products and the interior-query control, in milliseconds:

| Device | Segments | Gauss points/segment | Configuration JVP before → after | Abscissa JVP before → after | Interior pose before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 1 | 5 | 0.02649 → 0.02526 | 0.01920 → 0.02409 | 0.01872 → 0.01893 |
| CPU | 4 | 5 | 0.04993 → 0.04833 | 0.03275 → 0.03375 | 0.02166 → 0.02074 |
| CPU | 1 | 9 | 0.02901 → 0.02757 | 0.02082 → 0.02165 | 0.01948 → 0.01973 |
| CPU | 4 | 9 | 0.06037 → 0.05926 | 0.03719 → 0.03512 | 0.02588 → 0.02547 |
| CUDA | 1 | 5 | 0.50556 → 0.16843 | 0.42739 → 0.11885 | 0.39826 → 0.39811 |
| CUDA | 4 | 5 | 0.89148 → 0.54295 | 0.66413 → 0.34702 | 0.50354 → 0.53219 |
| CUDA | 1 | 9 | 0.58687 → 0.21166 | 0.52516 → 0.12629 | 0.41861 → 0.41764 |
| CUDA | 4 | 9 | 0.99937 → 0.67243 | 0.92237 → 0.52712 | 0.59783 → 0.55928 |

CUDA tip poses improve by **2.03–4.37×**; configuration JVPs by **1.49–3.00×**.
CPU constant-tip poses range from unchanged to **1.88× faster**. Runtime-abscissa
CPU queries show no consistent gain: the one-segment/nine-point case is 16% slower
(2.1 µs), while the other layouts vary by about ±2%. Corrected CPU abscissa JVPs
range from 6% faster to 25% slower (4.9 µs in the smallest case); their old
endpoint values were incorrect. Interior-query changes range from −6.5% to +5.7%
on CUDA and −4.2% to +1.3% on CPU. These results support a cached-tip optimization,
not a uniform speedup for every query.

All **52 saved-output comparisons passed**, with maximum absolute difference
`3.33e-16`. These compare old/new poses and configuration JVPs, plus final CPU/CUDA
outputs for every query, including the corrected abscissa JVP.

All **33 selected case/device checks passed**: 11 targeted CPU cases, the same
11 on CUDA, nine existing kinematics regressions, and two zero-configuration
derivative cases. Coverage includes all six fixed-basis families, both derivative
modes, first/reverse/mixed/second derivatives, one-sided finite differences,
heterogeneous quadrature, fixed/floating bases, and parameter updates. A runtime
callback check confirms exact scalar tip queries bypass resampling while nearby
interior queries still execute it. CUDA remains the compute device; the test's
callback is hosted on CPU.

[Raw cached-tip results](benchmarks/gvs-cached-tip.json) record settings, source
revisions, compiler cost summaries, and output comparisons. Reproduce a run with:

```bash
JAX_PLATFORMS=cpu WARP_CACHE_PATH=/tmp/soromox-warp-bench taskset -c 0 \
  python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-tip \
  --canonical-material --profile --segments 1 4 --linear-order 2 \
  --quadrature-points 9 --skip-derivatives \
  --queries pose pose_dynamic_s pose_interior pose_q_jvp pose_s_jvp
```

Use `JAX_PLATFORMS=cuda` for CUDA and `PYTHONPATH` pointing to the older checkout's
`src` for the baseline. Earlier optimization measurements are retained below;
the fixed-basis tip-pose columns are refreshed by this follow-up.

## JAX motion preparation and tip-pose optimization

The initial configuration-dependent JAX implementation spent most of its dynamics
execution time preparing local motion. A fresh four-segment, nine-point sigmoid
profile at `b15e4c3e` measured 0.686 ms for preparation and 0.744 ms for inertial
terms. Elastic force and damping queries took 0.010 and 0.018 ms. These are separate
compiled queries, not additive measurements of one executable.

Two implementation costs dominated:

1. Python expanded every Magnus cell into a separate JAX computation. Cells are
   independent until the spatial sweep; batching them within each segment exposes
   that independence and reduces the compiled program's duplication.
2. A JVP differentiated the complete SE(3) pose and body-subspace calculation to
   obtain acceleration bias. The implementation now differentiates only the local
   Magnus twist/Jacobian and reuses the optimized SE(3) exponential and directional
   left-Jacobian kernel already used by fixed-basis dynamics. The inverse-adjoint
   derivative contributes `-ad(v) @ v = 0` to the contracted bias. The changing
   strain Jacobian and its rate remain in the calculation, including custom fields.

The shared spatial sweeps, material integration, and fixed-basis dynamics kernels
are retained. The measured progression, in milliseconds, was:

| Four segments, nine Gauss points | Original | Batched cells | Batched cells + SE(3) kernel |
| --- | ---: | ---: | ---: |
| Motion preparation | 0.68578 | 0.18047 | 0.10243 |
| Inertial terms | 0.74444 | 0.22537 | 0.14877 |
| Inertial terms, batch 32 | 6.48989 | 5.29460 | 2.98627 |
| Full forward dynamics | 0.80280 | 0.28552 | 0.20609 |

Compiler-estimated preparation FLOPs dropped from 583,062 to 302,012, and estimated
bytes accessed from 2,317,584 to 1,607,064. These estimates describe the compiler's
operation model; they are not hardware counters.

### Why the configuration-dependent tip pose appeared faster

At that revision, `forward_kinematics(q, model.length)` still used generic
partial-cell handling and resampling. The cached-tip follow-up above removes
that resampling cost. **Both compared pose paths are value-only.** They evaluate
strain values without requesting a strain Jacobian, its rate, material projection,
or a dynamics solve. The fixed basis matrix is used to evaluate `B(s) @ q`;
although it also equals the strain Jacobian, that does not add a derivative
calculation to the pose query. Pose cost therefore need not
follow the dynamics ranking. The original fixed-basis traversal additionally used
a dynamically indexed segment scan and computed each cell exponential inside a
serial loop. The general traversal specialized each segment and worked with active
local coordinates. Even the **same fixed Legendre model and state** took 0.04257 ms
through the general traversal versus 0.05589 ms through its original fixed route.
This isolates an implementation difference from the choice of strain function.

The fixed route now specializes segment indices and the selected basis family,
batches cached-basis cell exponentials, and scans only their matrix products.
It retains cached bases, column ordering, and partial-cell resampling. The initial
four-segment/nine-point check reduced the fixed tip query to 0.02878 ms, close to
the sigmoid query's 0.02681 ms. Before the cached-tip follow-up, the fixed Legendre evaluator assembled the
partial-cell basis using row,
order, and polynomial-recurrence loops; sigmoid values use direct scalar shape
formulas. Those costs and compiler overhead could leave the sigmoid value-only
query faster in that comparison. This does not imply cheaper dynamics or equal approximation accuracy.

On accelerators, general value-only poses now also batch independent cell
exponentials before composing their transforms. CPU retains its small serial-cell
traversal. Pose-and-Jacobian integration retains its existing recurrence, providing
an independent comparison for the optimized pose's differentiated result.

The raw optimization measurements and final matched sweep are recorded in
[the JAX optimization artifact](benchmarks/gvs-jax-optimization.json). The matched
JAX tables below report the final sweep; the initial measurements remain in the
older artifacts for comparison. Reproduce the component profile with:

```bash
JAX_PLATFORMS=cpu WARP_CACHE_PATH=/tmp/soromox-warp-bench taskset -c 0 \
  python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-profile \
  --profile --strain sigmoid --segments 4 --quadrature-points 9 --linear-order 2 \
  --skip-derivatives --queries prepare elastic damping terms terms_batch32 dynamics pose
```

### Final CPU and CUDA checks

Across the final matching CPU layouts, configuration-dependent full forward dynamics
improved by **2.12–3.87×**, and dynamics terms for batch 32 by **1.25–2.23×**.
Fixed-basis forward dynamics and batched terms changed by −4.53% to +3.15%.
The fixed-basis dynamics algorithm is unchanged; the variation is small in these runs.

The additional JAX CUDA sweep uses four segments, nine Gauss points, six coordinates
per segment, FP64, and 500 synchronized calls. These are end-to-end compiled-query
latencies, including launches and synchronization, not CUDA-event kernel-only times.
Times below are milliseconds; ratios are relative to the fixed Legendre field.

| Operation | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| --- | ---: | ---: | ---: | ---: |
| Inertial terms, one state | 1.02141 | 1.34529 (1.32×) | 1.34910 (1.32×) | 2.15768 (2.11×) |
| Inertial terms, batch 32 | 1.15421 | 1.38399 (1.20×) | 1.43198 (1.24×) | 2.38425 (2.07×) |
| Full forward dynamics, one state | 1.15256 | 1.76793 (1.53×) | 1.68889 (1.47×) | 2.80794 (2.44×) |
| Tip pose, one state | 0.32646 | 0.31809 (0.97×) | 0.31752 (0.97×) | 1.27761 (3.91×) |

Against a fresh CUDA run of `b15e4c3e`, sigmoid preparation fell from 3.103 to
0.492 ms, full forward dynamics from 4.349 to 1.768 ms, batched terms from 4.522
to 1.384 ms, and tip pose from 0.846 to 0.318 ms. Fixed-basis forward dynamics
changed from 1.145 to 1.153 ms; its tip pose improved from 1.138 to 0.663 ms
in that phase and to 0.326 ms with cached tip samples. The fixed tip entry
above is refreshed; the other entries retain the prior optimized measurements.

All 99 saved-output comparisons pass. Inertial terms differ by at most
`3.30e-17` in absolute value and poses by `1.23e-15`. The largest relative
infinity-norm difference in full forward dynamics is `1.41e-9`. CPU uses the
spatial solve and CUDA the dense solve; the four-segment sigmoid/mixed benchmark
mass matrices have condition numbers of about `1.05e10`/`1.51e10`. The relative
mass-weighted CPU/CUDA acceleration differences stay below `2.72e-13`.
The raw artifact records per-operation errors, tolerances, conditioning, and
source revisions separately from the independent correctness tests.

The CPU sweep was recorded at `da2ac421`; the later GPU-only general-pose change
retains that CPU traversal. Final CUDA runs include the added batched pose path.

## Configuration-independent strain: against the PR base

Legendre order 1 in `kappa_y` and `kappa_z`, with 4 coordinates per segment.
All saved linear outputs, including CUDA graph outputs, match the base bit for bit.
Times below are milliseconds.

| Operation | Segments | Base | PR | Change |
| --- | ---: | ---: | ---: | ---: |
| JAX tip pose | 1 | 0.01909 | 0.01900 | -0.5% |
| JAX tip pose | 4 | 0.04454 | 0.04473 | +0.4% |
| JAX forward dynamics | 1 | 0.03235 | 0.03284 | +1.5% |
| JAX forward dynamics | 4 | 0.07362 | 0.07235 | -1.7% |
| JAX forward dynamics, batch 32 | 1 | 0.25355 | 0.25305 | -0.2% |
| JAX forward dynamics, batch 32 | 4 | 1.29091 | 1.28992 | -0.1% |
| Warp CPU dynamics terms, batch 32 | 1 | 0.31216 | 0.31496 | +0.9% |
| Warp CPU dynamics terms, batch 32 | 4 | 1.09638 | 1.07661 | -1.8% |
| Warp CUDA cell/chain graph, batch 1 | 1 | 0.07465 | 0.07575 | +1.5% |
| Warp CUDA cell/chain graph, batch 1 | 4 | 0.18316 | 0.18423 | +0.6% |
| Warp CUDA cell/chain graph, batch 32 | 1 | 0.07818 | 0.07949 | +1.7% |
| Warp CUDA cell/chain graph, batch 32 | 4 | 0.18723 | 0.18843 | +0.6% |
| JAX analytical forward-dynamics JVP | 1 | 0.04886 | 0.04818 | -1.4% |
| JAX analytical forward-dynamics JVP | 4 | 0.13638 | 0.13444 | -1.4% |
| JAX analytical forward-dynamics VJP | 1 | 0.05787 | 0.05809 | +0.4% |
| JAX analytical forward-dynamics VJP | 4 | 0.15419 | 0.15172 | -1.6% |

Across the measured compiled CPU queries, changes range from −3.5% to +2.7%.
Native CUDA cell/chain execution changes by +0.6% to +1.7%. The measured linear
execution paths therefore show no significant compute regression. JAX dynamics
and derivative compiler cost dictionaries match; sampled-pose preparation has
slightly lower reported byte traffic.

Construction is more expensive: the one-segment call changed from 2029 to
2352 ms (+15.9%), and the four-segment call from 1544 to 1849 ms (+19.8%). These
single measurements include preparation/compilation and share a process in each
run; they are not warmed construction medians. Unjitted public forward dynamics
improved from 0.620 to 0.146 ms and from 0.693 to 0.251 ms respectively.

## Configuration-dependent strain

Sigmoid and Gaussian models have two bending components with three coordinates
each (6 per segment); the mixed model sums order-1 linear `kappa_y` and sigmoid
`kappa_z` (5 coordinates). All use canonical physical materials. Nonzero amplitude
and shape coordinates avoid singular parameterizations. Exact states are in the
script. These are new workloads, not equivalent physical-state replacements for
the linear baseline.

Times are milliseconds for an entire batch of 32:

| Field | Segments | Coordinates | JAX CPU terms | Warp CPU terms | Native CUDA cell/chain graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| sigmoid | 1 | 6 | 0.68803 | 0.68078 | 0.15214 |
| sigmoid | 4 | 24 | 3.52672 | 2.59206 | 0.26027 |
| gaussian | 1 | 6 | 0.68178 | 0.64980 | 0.13238 |
| mixed | 1 | 5 | 0.68314 | 0.60676 | 0.14816 |

The CUDA graph column excludes preparation that is included in the CPU columns;
do not interpret their ratio as an end-to-end backend speedup. Native dynamics
terms agree with JAX within `rtol=3e-8, atol=3e-9`; the largest saved absolute
difference is 1.39e-12. Graph outputs are also checked against JAX inside the runner.

Forward-dynamics directional products for sigmoid fields, on CPU:

| Segments | JVP: AD | JVP: analytical | VJP: AD | VJP: analytical |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.26598 | 0.21323 | 0.38018 | 0.35844 |
| 4 | 1.30782 | 0.95329 | 2.43163 | 2.53722 |

Analytical JVPs are faster in these cases. The four-segment analytical VJP is
slightly slower than AD. Both modes pass comparison at `rtol=3e-6, atol=3e-7`.
Derivative timings are JAX state products, not native Warp Tape-backward timings.

The subsequent [correctness validation](gvs-correctness-validation.md) passed
78 selected cases, including 30 CUDA cases for native values, gradients, directional
products, and recorded graph replay. Benchmark value comparisons below supplement
that correctness evidence.

## Direct comparison at matching model dimensions

This additional sweep compares configuration-independent Legendre fields directly
with sigmoid, Gaussian, and mixed parameterizations on the PR implementation.
Every comparison uses **the same segment count, quadrature count, six coordinates
per segment, geometry, physical material, precision, and batch size**. Layouts are
1/4 segments and 5/9 Gauss points per segment (6/24 total coordinates). The fixed
basis uses Legendre order 2 for both bending components. The mixed field combines
order-2 Legendre `kappa_y` with sigmoid `kappa_z`; each contributes three coordinates.
All fields use the canonical physical-material interface. The JAX tables use the
optimized implementation from the new JAX artifact. The Warp tables retain their
original measurements, whose source revision precedes the public-name cleanup;
that cleanup changed names/imports only, and the JAX optimization does not change
native Warp kernels. Earlier JAX timings remain in the original matched artifact.

Runs were sequential, pinned to host core 0, on the hardware/software above, with
500 warmed measurements. Tables give **milliseconds**, with the runtime ratio to
the fixed Legendre field in parentheses: **larger ratios mean slower execution**.
Configurations differ between parameterizations; these compare computational cost
at matching dimensions, not equal physical strain or equal approximation accuracy.
These are PR-versus-PR comparisons; the earlier `origin/main` comparison remains
the regression baseline.


### JAX CPU dynamics terms, batch 32

Mass matrix, velocity bias, and gravity effort for the entire batch.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.20748 | 0.34253 (1.65×) | 0.34357 (1.66×) | 0.34149 (1.65×) |
| 4 | 5 | 1.08179 | 2.84950 (2.63×) | 2.85838 (2.64×) | 1.72475 (1.59×) |
| 1 | 9 | 0.35870 | 0.60325 (1.68×) | 0.61457 (1.71×) | 0.87025 (2.43×) |
| 4 | 9 | 1.84397 | 2.97969 (1.62×) | 3.00352 (1.63×) | 2.98893 (1.62×) |

### Warp CPU dynamics terms, batch 32

Same outputs and batch size as the JAX CPU terms query, through the native execution wrapper.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.37501 | 0.67829 (1.81×) | 0.65924 (1.76×) | 0.67300 (1.79×) |
| 4 | 5 | 1.43340 | 2.60013 (1.81×) | 2.48613 (1.73×) | 2.62367 (1.83×) |
| 1 | 9 | 0.48611 | 0.97616 (2.01×) | 0.93334 (1.92×) | 0.97996 (2.02×) |
| 4 | 9 | 2.22684 | 4.20921 (1.89×) | 4.04310 (1.82×) | 4.21081 (1.89×) |

### Native Warp CUDA cell/chain, batch 32

CUDA-event graph timing excludes state gathering, fixed-joint preparation, JAX dispatch/transfers, material projection, and the acceleration solve. Compare fields within this table; its ratio to a CPU table is not an end-to-end backend speedup.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.08456 | 0.15214 (1.80×) | 0.13257 (1.57×) | 0.16262 (1.92×) |
| 4 | 5 | 0.19249 | 0.25996 (1.35×) | 0.24071 (1.25×) | 0.27112 (1.41×) |
| 1 | 9 | 0.11375 | 0.18051 (1.59×) | 0.16155 (1.42×) | 0.19100 (1.68×) |
| 4 | 9 | 0.29575 | 0.36192 (1.22×) | 0.34204 (1.16×) | 0.37230 (1.26×) |

### JAX CPU forward dynamics, one state

Includes material forces and acceleration solve; identical physical-material ownership across all fields.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.03286 | 0.04183 (1.27×) | 0.04132 (1.26×) | 0.04805 (1.46×) |
| 4 | 5 | 0.07918 | 0.15633 (1.97×) | 0.15528 (1.96×) | 0.17535 (2.21×) |
| 1 | 9 | 0.04068 | 0.05277 (1.30×) | 0.05285 (1.30×) | 0.05981 (1.47×) |
| 4 | 9 | 0.10946 | 0.20880 (1.91×) | 0.20625 (1.88×) | 0.22689 (2.07×) |

### JAX CPU tip pose, one state

Value-only pose at the backbone tip for every field. The fixed column uses the
cached-tip follow-up; the other columns retain the prior optimized measurements.
No strain derivatives are requested by either path.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.00999 | 0.00943 (0.94×) | 0.00960 (0.96×) | 0.01525 (1.53×) |
| 4 | 5 | 0.02102 | 0.02095 (1.00×) | 0.02188 (1.04×) | 0.03508 (1.67×) |
| 1 | 9 | 0.01083 | 0.01102 (1.02×) | 0.01093 (1.01×) | 0.01545 (1.43×) |
| 4 | 9 | 0.02917 | 0.02693 (0.92×) | 0.02722 (0.93×) | 0.04579 (1.57×) |

### Diagnostic JAX GPU dynamics terms, one state

Synchronized host-observed latency with one host CPU core. Ratios describe these runs; host-dispatch variability discussed below limits their reproducibility.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.21079 | 0.66163 (3.14×) | 0.66896 (3.17×) | 2.69234 (12.77×) |
| 4 | 5 | 0.69942 | 2.33450 (3.34×) | 2.48995 (3.56×) | 5.15561 (7.37×) |
| 1 | 9 | 0.34020 | 1.02822 (3.02×) | 1.10336 (3.24×) | 4.75982 (13.99×) |
| 4 | 9 | 1.01478 | 3.95329 (3.90×) | 4.12892 (4.07×) | 8.50283 (8.38×) |

### Diagnostic Warp GPU dynamics terms, one state

Synchronized JAX-to-Warp wrapper latency, including preparation and dispatch. These are not CUDA-event kernel timings; see the host-dispatch variability caveat below.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.13953 | 0.15541 (1.11×) | 0.14416 (1.03×) | 0.16279 (1.17×) |
| 4 | 5 | 0.27377 | 0.40273 (1.47×) | 0.26684 (0.97×) | 0.32172 (1.18×) |
| 1 | 9 | 0.17010 | 0.17585 (1.03×) | 0.20479 (1.20×) | 0.19034 (1.12×) |
| 4 | 9 | 0.49140 | 0.43506 (0.89×) | 0.53904 (1.10×) | 0.56437 (1.15×) |

All saved outputs are finite. Native CPU and CUDA graph terms agree with JAX CPU at `rtol=3e-8, atol=3e-9`; maximum absolute discrepancy across the sweep is 2.93e-12. Each CUDA graph is also checked against JAX on the GPU inside the runner.

The [matched raw results](benchmarks/gvs-strain-matched-layouts.json) preserve settings, configurations, timings, compiler cost summaries, script hash, and validation errors. Batch-1 terms and native graphs are included there. These measurements cover forward computation; the earlier derivative tables are separate workloads.

Reproduce each row by choosing `FIELD=linear`, `sigmoid`, `gaussian`, or `mixed`,
and `POINTS=5` or `9`. Keep runs sequential:

```bash
FIELD=sigmoid
POINTS=5
export WARP_CACHE_PATH=/tmp/gvs-warp-cache
JAX_PLATFORMS=cpu taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/matched-cpu --canonical-material --warp --strain "$FIELD" --linear-order 2 --quadrature-points "$POINTS" --segments 1 4 --skip-derivatives --queries pose dynamics jax_terms jax_terms_batch32 warp_terms warp_batch32
JAX_PLATFORMS=cuda taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/matched-cuda --canonical-material --warp --strain "$FIELD" --linear-order 2 --quadrature-points "$POINTS" --segments 1 4 --skip-derivatives --queries jax_terms warp_terms --native-graph
```

## GPU host-dispatch variability

Synchronized JAX-to-Warp latency was variable on both revisions for these small
GPU workloads. For example, the four-segment pose/Jacobian query measured
0.250–0.280 ms on the base and 0.251–0.374 ms on the PR in separate single-core
runs; its batch-32 counterpart measured 0.260–0.353 ms and 0.274–0.389 ms.
Giving host dispatch four CPU cores did not consistently remove the variation.
All those measurements are retained in the raw artifact. They are diagnostic
latency results, not evidence of a consistent speedup or regression. The native
CUDA-event comparison above isolates cell/chain compute from most host overhead.
GPU clocks were not locked; broader latency and scale profiling remains Stage F work.

## Reproduction

Run from this PR checkout in an environment with the versions above. Extract the
baseline source separately so both runs use the same benchmark script and packages:

```bash
mkdir -p /tmp/gvs-base
git archive d87f35feb43e60f24649bb41cbfb15fc7678ff86 src | tar -x -C /tmp/gvs-base
export WARP_CACHE_PATH=/tmp/gvs-warp-cache

PYTHONPATH=/tmp/gvs-base/src JAX_PLATFORMS=cpu taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-base-cpu --warp
JAX_PLATFORMS=cpu taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-pr-cpu --warp
JAX_PLATFORMS=cpu taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-sigmoid-cpu --warp --strain sigmoid
JAX_PLATFORMS=cpu taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-gaussian-cpu --warp --strain gaussian --segments 1 --skip-derivatives
JAX_PLATFORMS=cpu taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-mixed-cpu --warp --strain mixed --segments 1 --skip-derivatives

PYTHONPATH=/tmp/gvs-base/src JAX_PLATFORMS=cuda taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-base-cuda --warp --skip-derivatives --queries warp_terms --native-graph
JAX_PLATFORMS=cuda taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-pr-cuda --warp --skip-derivatives --queries warp_terms --native-graph
JAX_PLATFORMS=cuda taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-sigmoid-cuda --warp --strain sigmoid --skip-derivatives --queries warp_terms --native-graph
JAX_PLATFORMS=cuda taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-gaussian-cuda --warp --strain gaussian --segments 1 --skip-derivatives --queries warp_terms --native-graph
JAX_PLATFORMS=cuda taskset -c 0 python tools/benchmarks/benchmark_gvs_linear_interface.py /tmp/gvs-mixed-cuda --warp --strain mixed --segments 1 --skip-derivatives --queries warp_terms --native-graph
```

Each run writes timing/cost JSON and numerical NPZ outputs. Keep runs sequential.
The CUDA commands require GPU access; the original restricted sandbox exposed
only CPU, so GPU measurements and CUDA tests were run with host device access.
The raw artifact records the exact query filters and host affinities used for
the additional latency measurements.
