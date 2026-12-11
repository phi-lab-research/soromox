# GVS correctness validation

Configuration-dependent strain parameterizations use the shared GVS system,
derivative, and native Warp tests. This report records the additional validation
for PR #280. It complements the [performance report](gvs-strain-benchmarks.md).

## JAX CUDA intermediate reuse and larger chains

The shared changes passed **38 selected case/device checks: 19 CPU and 19 CUDA**.
Existing tests cover serial motion histories, separate inverse dynamics,
distinct-state batches, floating/full/tip inertia, custom fields, analytical JVP/VJP,
higher derivatives, ordinary dynamics without runtime autodiff, and fixed-basis
references. The existing large-chain test now covers 51/96/99 coordinates and a
96-coordinate fixed-basis model. It checks inertial terms against inverse dynamics
and the acceleration solve through the independent equation residual. Both CPU
and CUDA workflow selections retain this shared test.

All 30 paired smaller-model and CPU-control outputs pass `rtol=3e-8, atol=3e-9`;
27 are bitwise identical. At sixteen segments, all four final inertial-term
comparisons pass `rtol=2e-9, atol=1e-11`. All eight final acceleration comparisons
exceed the original componentwise saved-output tolerance. This is recorded
explicitly; existing tolerances are unchanged. The matrices have condition numbers
between `3.6e8` and `3.9e12`. The largest relative acceleration difference in norm
is `6.30e-07`, while the largest independent normalized equation
residual across both schedules is `1.50e-17`. Agreement of forces
and backward stability do not guarantee componentwise acceleration accuracy for
these ill-conditioned models.

These are selected local checks, not a full suite or hosted workflow run.
[The raw artifact](benchmarks/gvs-jax-cuda-fusion-boundaries.json) records exact
selections, summaries, numerical diagnostics, scripts and source hashes. The
[performance report](gvs-strain-benchmarks.md) describes the final CUDA cutoff
and distinguishes final results from isolated compiler-boundary experiments.

## Prepared material quadrature

Reusing normalized material quadrature passed **20 selected checks: 10 CPU and
10 CUDA**. Existing shared tests cover sectional material matrices, length and
material updates, coordinate transforms, floating/full inertia, energy/power,
public higher derivatives, and ordinary dynamics without AD transforms. The last
guard also rejects runtime quadrature regeneration after model construction.
All 32 paired GPU benchmark outputs pass `rtol=3e-8, atol=3e-9`; 30 are bitwise
identical. No tolerance was changed. Exact selections, profiles, repeated timing
controls, and source hashes are in the
[raw artifact](benchmarks/gvs-jax-material-quadrature.json).

## Warp CPU derivative reuse

The CPU cache and shared CUDA preparation passed **59 selected checks: 35 CPU
and 24 CUDA**. The existing cell replay test now includes cached and uncached CPU
execution along with both CUDA schedules, at batches 1/3/17/128. It poisons storage,
changes states/weights/coordinate incidence, and checks dense weights, aliases,
padding, inactive terms, and zero velocity against per-column evaluation.
Public CPU routing checks distinct batches through 512 against JAX. Recorded
floating/full-inertia gradients and finite differences pass, as do directional
products for fixed, sigmoid, Gaussian, and mixed fields. The shared correctness
workflow selects the CPU replay cases and retains CUDA coverage.

[Raw validation and timings](benchmarks/gvs-warp-cpu-derivative-reuse.json) include
all selected summaries and paired finite-output comparisons. These are local
selected checks, not a full suite or hosted workflow run.

## JAX CUDA composition and static basis evaluation

The shared CUDA motion composition and static basis evaluation passed **80 selected
case/device checks (35 CPU, 45 CUDA)** in the existing GVS tests. CUDA jobs assert
that JAX is using a GPU. Six basis cases were repeated on each device after adding
integer and float32 abscissas; these repeats are not counted twice.

- Independent NumPy polynomial and closed-form references cover all six basis
  families, unequal orders, noncanonical component order, empty components,
  endpoints, and orders above the unrolling limit. Values, explicit abscissa
  derivatives, JVP, VJP, and second derivatives agree. The monomial recurrence
  avoids undefined intermediate negative powers in second derivatives at zero.
- Legacy cached fixed-basis operands remain bitwise equal to their references.
  Fixed-basis mass/inverse-dynamics checks, independent spatial integration,
  JVP/VJP, batches, and parameter updates pass on CPU and CUDA.
- Complete parallel motion histories agree with the serial recurrence for five
  model layouts, including floating bases, full/tip inertias, custom fields, and
  mixed chains. Inertial efforts and derivative products agree with separate
  inverse dynamics; distinct-state batches also check the projected assembly.
- Independent continuum integrals, coordinate-transform references, energy/power
  identities, public higher derivatives, configuration/abscissa derivatives, and
  no-AD guards cover the shared mechanics. Public Warp routing remains checked
  for sigmoid, Gaussian pulse, and mixed fields.

Exact selections and summaries are recorded in
[the CUDA composition artifact](benchmarks/gvs-jax-cuda-prefix.json).
These are selected local checks, not a full-repository run or a hosted GPU result.

## JAX inertial projection

Direct projection passed **51 selected case/device checks (32 CPU, 19 CUDA)**
in the existing shared GVS tests. CUDA runs explicitly assert a GPU device.

- Three new batch-32 cases cover sigmoid, Gaussian pulse, and composed fields,
  moving joints, noncanonical fixed-basis children, heterogeneous quadrature,
  distinct states, and zero velocity. Both direct batch inputs and a packed-state
  `vmap` agree with the separate inverse-dynamics recurrence for mass, bias, and gravity.
- A 51-coordinate general chain checks the large-model recursive fallback
  against inverse dynamics on CPU and CUDA.
- Five extended inertial-action cases compare the projected `M @ qdd + Cqd + G`
  and its JVP/VJP to backward inverse dynamics and existing analytical directions.
  They include a floating base, custom fields, full sectional/tip inertia, and mixed chains.
- Existing independent continuum integrals, physical identities, coordinate-transform
  references, degenerate fields, public higher derivatives, custom-field parameter/rollout
  gradients, and no-AD guards validate the shared mechanics. Native public CUDA routing
  remains checked for sigmoid, Gaussian pulse, and mixed fields.

The benchmark controls also passed **164 saved-array comparisons**
with `rtol=3e-8, atol=3e-9`; the paired fixed-basis CPU arrays are bitwise identical.
One additional mixed-model CUDA acceleration comparison is recorded separately:
two entries exceed this tolerance, with a maximum relative difference of `7.30e-8`.
Its mass condition number is `1.51e10`; CPU and CUDA solve backward errors are
`1.71e-18` and `1.27e-18`. Both satisfy the same mechanical equation to near machine
precision. No output tolerance was widened to count this as an ordinary array pass.
[Raw results](benchmarks/gvs-jax-inertial-projection.json) record exact selections,
counts, timings, references, and invocation controls. The new and extended tests
are selected by the existing CPU workflow and its opt-in CUDA job. These are
selected local checks, not a full-repository run or hosted GPU workflow result.

## JAX cell and material projection

The JAX cell batching, contracted tangent-rate action, and combined material
projection passed **81 selected case/device checks: 50 CPU and 31 CUDA** in the
existing shared tests. CUDA runs assert a GPU device explicitly. An initial
sandbox run could not access CUDA and fell back to CPU; it is excluded from
these counts. Float32 matrix references use highest matmul precision to avoid
TF32 rounding; this changes only reference evaluation in the test.

- 15 CPU SE(3) cases and 10 CUDA cases cover float32/float64 rate actions at zero,
  small rotations, and both sides of the float64 tangent threshold. Independent
  exponential series check the values; full matrix actions and AD check forward
  and reverse derivatives. The ten new CPU cases were rerun after selecting
  reference precision.
- 22 CPU and 7 CUDA mechanics cases include independent NumPy/SciPy continuum
  integrals (CPU), physical identities, degenerate/localized fields, moving
  joints, mixed field layouts, noncanonical fixed-basis component order,
  heterogeneous quadrature, full inertia, floating bases, and material/length
  derivatives. Combined material effort is checked against separate elastic and
  damping operators and against a coordinate-transformed fixed-basis model.
- 13 CPU and 11 CUDA derivative cases check ordinary built-in dynamics with AD
  transforms forbidden, analytical JVP/VJP and column products, public force and
  energy rules, higher derivatives, and custom-field physical-parameter/rollout
  gradients. CPU coverage also includes routed passive-element Hessians.
- Three CUDA cases compare public Warp execution and JAX transformations for
  sigmoid, Gaussian, and mixed fields, including batches of 3 and 512 states and
  retained evaluations. Native Warp dispatch keeps its existing material path.

Exact commands, platforms, case counts, and durations are stored in
[the raw validation and benchmark artifact](benchmarks/gvs-jax-cpu-cell-material.json).
The existing correctness workflow now selects the contracted-action and material
projection checks on CPU and on its opt-in CUDA runner. Formatting, Ruff, workflow
YAML, whitespace, and the documentation build are checked separately. These are
selected local checks, not a new full-repository or hosted GPU workflow run.

## CUDA strain derivative reuse

The CUDA derivative-cache change passed **58 selected checks (15 CPU, 43 CUDA)** in the existing
`tests/execution/warp/test_gvs.py`, plus **24 repeated direct CUDA checks with
Warp 1.16.0**. Public JAX FFI integration was checked with Warp 1.17.0.

- Shared-memory and cached schedules cover batches 1/3/17/128, wide and padded
  columns, inactive terms, dense spatial weights, and coordinate aliases within
  a term. All matching partial derivatives must accumulate.
- Cached execution poisons the derivative buffer before every replay, then changes
  configuration, velocity,
  weights, or coordinate incidence. All cache entries must become finite, inactive
  terms must become exactly zero, and all five cell outputs must agree with the
  per-column reference at `rtol=3e-11, atol=3e-12`. Zero velocity gives exactly
  zero motion and acceleration-bias outputs.
- Native CPU/CUDA state gradients, physical-parameter gradients, material energies
  and forces, full inertia, floating bases, and retained evaluations are checked
  against JAX and finite differences. Recorded graph replay also checks updated
  states and field weights.
- Public CUDA mechanics at batches 3 and 512 and analytical derivative routing
  agree with JAX. Dense native strain columns also agree with pose differences.
- Every native timing case compares all five cell outputs and all mechanical
  terms against saved validated reference outputs. Paired public CPU/CUDA queries
  compare finite saved outputs between revisions.

These are selected local checks, not a fresh run of the entire repository suite.
The raw benchmark artifact records source hashes, timing scripts, numerical
comparisons, and the exact test summaries.

## CUDA preparation schedules

The shared-memory and cached two-launch schedules passed **49 selected checks**
(11 CPU, 38 CUDA), plus **24 repeated CUDA checks on Warp 1.16.0**. All tests remain
in `tests/execution/warp/test_gvs.py`. The Warp 1.16 repeat covers direct CUDA
kernels; the public JAX FFI integration was checked with Warp 1.17.

- Both schedules run the same field, padding, graph-replay, and zero-velocity cases
  for batches of 1/3/17/128. Cached projection includes active columns beyond lane
  seven and partially filled blocks. All five cell outputs match the per-column
  reference at `rtol=3e-11, atol=3e-12`.
- Public CUDA mechanics is compared with JAX for batches of 3 and 512 states for
  sigmoid, Gaussian, and mixed fields. Two evaluations remain live while their
  results are checked, exercising workspace lifetime and output ownership.
- The existing analytical JAX derivative-routing checks and native CPU/CUDA
  recorded state-gradient checks pass with the shared projection formula,
  including moving/floating bases, full inertia, random cotangents, and finite
  differences. Recorded physical-parameter gradients also pass on CPU and CUDA
  for heterogeneous fields with shared numeric leaves.

The benchmark sweep checks every measured model/batch against JAX. Fresh baseline
replays use exactly the same native inputs and compare all five cell outputs and
all three mechanical terms. The existing GPU workflow selects both schedules via
the expanded shared test parameterization.

## Shared CUDA preparation validation

The CUDA preparation change at `f81d820e` passed **32 selected case/device checks**: 10 CPU
and 22 CUDA. Nine CUDA edge-case checks were also repeated successfully with
Warp 1.16.0, the declared minimum version; the main run used Warp 1.17.0.

| Coverage | CPU | CUDA |
| --- | ---: | ---: |
| Native dynamics and recorded gradients | 10 | 10 |
| Shared cell preparation, wide/padded columns, partial blocks, graph replay | 0 | 9 |
| Public batched mechanics and analytical derivative routing against JAX | 0 | 3 |

All checks live in `tests/execution/warp/test_gvs.py`. The cooperative-cell cases
cover sigmoid, Gaussian, and mixed fields, batches of 1/3/17 different states,
active columns beyond lane seven, and partially occupied final blocks. Outputs
are initialized with NaNs before each replay. Updated configuration, velocity,
and field weights must match the per-column reference for all five cell outputs
at `rtol=3e-11, atol=3e-12`. Zero velocity must give exactly zero velocity and
acceleration-bias outputs.

The public CUDA cases compare batches of different states with JAX, including
zero velocity, and retain analytical directional-derivative checks. Native
recordings are tested with fixed/floating bases, diagonal/full sectional inertia,
two retained evaluations, random cotangents, JAX gradients, and finite differences.
Recorded execution retains its existing kernel; it shares the preparation and
projection formulas with the cooperative kernel.

The timing sweep additionally checks every measured model/batch against JAX and
compares the five cell outputs between CUDA strategies. Fixed-basis kernels and
all pre-existing cell functions have unchanged syntax trees; only the host launch
selection changes. The cooperative kernel compiles independently, preserving the
existing fixed-basis and CPU modules. The opt-in GPU workflow now includes the
cooperative-cell tests and public CUDA routing cases.

## Analytical strain motion and shared cell preparation

The implementation at `521b9499` passed **76 distinct local case/device selections**
(50 CPU and 26 CUDA). Repeated checks during implementation are not counted twice.

| Coverage | CPU | CUDA |
| --- | ---: | ---: |
| Local strain/Magnus values and derivative actions | 13 | 13 |
| Ordinary built-in dynamics without AD transforms | 3 | 3 |
| Inertial directions and analytical JVP/VJP comparisons | 5 | 0 |
| Higher-order dynamics and energy derivatives | 2 | 0 |
| Custom-field parameter and rollout gradients | 1 | 0 |
| Routed actuation and passive-force Hessians | 2 | 0 |
| Independent integrals, physical identities, mixed/fixed comparisons, degenerate shapes | 14 | 0 |
| Native dynamics and recorded gradients | 10 | 10 |

The existing local-motion test now independently differentiates the public strain
increment to check the contracted analytical sampler. Directions include the
configuration, velocity, abscissa, reference strain, angular scale, and numeric
custom-field parameters. The shared Magnus test compares contracted acceleration
against second directional derivatives of the strain-only twist formula.

The ordinary-dynamics guard replaces JAX's `jvp`, `vjp`, `jacfwd`, `jacrev`, `grad`,
and `hessian` entry points with failures before tracing forward dynamics. Sigmoid,
Gaussian, and composed fields must still run, including a moving joint and a
fixed-basis segment. This check runs with analytical output-gradient rules disabled:
explicit built-in strain derivatives are part of ordinary dynamics. Custom fields
retain their local AD fallback.

The final sparse Magnus formulas were rechecked against the independent continuum
integrals, moving/floating inertial derivatives, and higher-order derivatives. The
shared Warp tests compare ordinary cell execution with recorded execution, two
retained evaluations, random cotangents, JAX gradients, and finite differences on
both CPU and CUDA. CPU reuses prepared cell data across columns; CUDA and recorded
execution retain column parallelism through the same projection helper.

The existing GVS correctness workflow now selects the local-motion, Magnus, and
no-AD-transform guards on CPU and in its opt-in CUDA job. The 16-case selection and
workflow YAML were checked locally. These results do not claim a fresh run of the
entire repository suite or a completed hosted GPU workflow.

## Independent references

`tests/systems/test_gvs.py` now includes a NumPy/SciPy reference for a circular
rod bending in a plane. It independently evaluates linear, sigmoid, Gaussian,
and composed curvature formulas and their coordinate derivatives. An adaptive
DOP853 solve integrates the angle, position, and their sensitivities. Separate
80-point Gauss quadrature integrates physical kinetic, gravitational, elastic,
and viscous terms. This reference does not call production strain, Magnus,
SE(3), material, or dynamics helpers.

The test compares pose, geometric Jacobian, mass matrix, gravity, elastic effort,
damping, energies, and inverse dynamics. Velocity bias follows from finite
differences of the reference mass matrix and the Euler–Lagrange equations. Two
finite-difference steps must agree. Production quadrature is refined from 6 to
18 points; discrepancies above the reference error floor must decrease, and the
fine result must meet explicit absolute/relative tolerances. The material
reference uses the package's scalar Kelvin–Voigt convention: bending viscosity
is `3 * eta * I`, independently of Young's modulus.

The existing spatial SE(3) ODE reference covers noncommuting bending axes. A new
two-segment reference uses an invertible, coupled coordinate transformation of a
linear model, with revolute and prismatic joints. It checks off-diagonal strain
coordinate derivatives and the extra acceleration term in transformed dynamics,
as well as material force, energy, pose, and Jacobian consistency.

## Physical identities, derivatives, and difficult coordinates

For each built-in field and a linear/Gaussian sum, reproducible perturbed states
check mass symmetry and positive definiteness, kinetic-energy Hessians, the
Coriolis power identity, potential-energy gradients, viscous dissipation, and
forward/inverse dynamics consistency. Random directions and cotangents compare
analytical inverse-dynamics JVPs with ordinary AD, VJP duality, and two central
finite-difference step sizes.

Zero amplitude, zero shape scale, and duplicate composed modes must produce
finite values with the expected rank deficiency. These tests deliberately do
not require a dynamics solve in singular coordinates. Narrow features near both
ends of the backbone must converge under spatial refinement. Signed extreme
shape scales must retain finite strain values and first derivatives.

An independently written explicit midpoint integrator tests free and damped
trajectories for all four field layouts. Energy plus integrated viscous loss
must converge under time-step refinement. A floating model with a custom
configuration-dependent field checks instantaneous world angular/linear momentum
and energy balance, then conservation under time-step refinement. These checks
exercise the quaternion configuration-rate mapping as well as mechanics.

## Explicit native device checks

The shared Warp fixture selects `cpu` and `cuda:0` explicitly and restores the
previous device. CUDA cases skip only when CUDA is unavailable. Dynamics and
material recordings, heterogeneous physical parameter preparation, and tendon
actuation are evaluated on the selected device; outputs are compared with JAX.
Dynamics gradients use random output cotangents and finite-difference directions.
Physical gradients cover length, density, section coefficients, Young's modulus,
shear modulus, and viscosity for heterogeneous linear/sigmoid/Gaussian/mixed
models, with two finite-difference steps. Tendon force projection is also checked
against the path-length derivative (virtual work).

The existing shared directional and graph replay cases cover CPU/CUDA JVP/VJP
products, fixed/floating kinematics, component ordering, and replay after state
and field updates. In these native tests JAX references run on CPU; Warp arrays
and native recordings use the explicitly requested device.

## Results (2026-12-09)

All **78 distinct selected cases passed** on an Intel Core Ultra 9 285K and an
NVIDIA GeForce RTX 5090, using Python 3.12.13, JAX/JAXlib 0.11.0, Equinox 0.13.7,
Warp 1.17.0, and FP64. JAX references ran on CPU; native CUDA checks used host
device access.

| Validation group | Result |
| --- | --- |
| Independent dynamics, physical identities/derivatives, singular/localized shapes | 10 passed |
| Coupled moving-joint transformation and free/damped trajectory convergence | 9 passed |
| Floating momentum and energy conservation | 1 passed |
| Native dynamics, materials, heterogeneous physical gradients, and actuation | 38 passed (19 CPU, 19 CUDA) |
| Directional kinematics and recorded graph replay | 20 passed (9 CPU, 11 CUDA) |

After adding the full six-leaf physical gradient checks and tendon virtual-work
assertions, all 12 affected native cases were rerun and passed. The two
singular/localized-shape cases were also rerun after adding duplicate composed
modes. These repeats are included in the 78 distinct cases, not counted again.
There were no skips in the selected runs. Other test groups were deselected;
this is targeted correctness validation rather than a claim that the entire
repository suite was rerun. No production numerical changes were required.
Ruff checks/formatting, diff whitespace checks, workflow YAML parsing/test
selection, and the documentation build also passed. The workflow configuration
was checked locally; hosted CI and the optional registered GPU runner are
separate from these local results.

After the public parameterization names were clarified, an additional focused
run passed 44 system/interface/derivative cases and 26 native CPU/CUDA cases.
All public exports and the updated migration examples were checked. The 21
changed Python files have identical normalized syntax trees after reversing the
class-name/import-path changes; no numerical algorithms changed. The matched
benchmark sweep was completed before that naming cleanup, with its original
source revision and runner hash retained in the raw results.

## Reproduction and automation

Use the project test environment with FP64 enabled. For host CUDA execution,
ensure Warp can see the device even if JAX uses CPU:

```bash
export JAX_PLATFORMS=cpu
export WARP_CACHE_PATH=/tmp/soromox-warp-validation
python -m pytest tests/systems/test_gvs.py -q \
  -k 'independent_spatial_integrals or parameterized_physical_identities or parameterized_degenerate or coupled_coordinate_transform or parameterized_trajectory_energy or floating_parameterized_momentum'
python -m pytest tests/execution/warp/test_gvs.py \
  tests/execution/warp/test_gvs_directional.py \
  tests/execution/warp/actuation/test_threadlike.py -q \
  -k 'native_strain_dynamics_and_recorded_gradients or native_sectional_material or recorded_gvs_physical_parameters_and_heterogeneous_fields or gvs_field_actuation or directional_gvs_products or spatial_floating_directional or recorded_gvs_cuda_graph'
```

The `GVS correctness` workflow runs independent references, physical checks, and
native CPU cases on relevant PRs, including drafts. Weekly/manual runs include
trajectory checks. Native cases run in separate processes to bound compiler
memory. The manual `run_cuda` option requires a registered runner with
`self-hosted`, `linux`, `x64`, and `gpu` labels and fails if CUDA is unavailable;
this change does not provision that runner. The GPU job is not automatically
run on pull-request code.

## Scope

These tests provide complementary evidence: continuum references, exact coordinate
transformations, physical identities, derivative comparisons, and backend parity.
They do not prove correctness for arbitrary user-defined fields or all spatial
resolutions. The independent dynamics reference is planar; spatial chains,
floating bases, and full inertia are additionally exercised through transformed
models and the shared JAX/native suites. Rank-deficient coordinates remain a
modeling limitation. Native configuration-dependent straight-span routing remains
unsupported. That validation-only extension changed tests, CI, and documentation;
the subsequent performance work is recorded below.

## JAX motion-preparation optimization

The motion optimization in `da2ac421` and subsequent GPU pose optimization
passed **77 distinct case/device selections**:

- 41 shared GVS kinematics/dynamics/derivative cases, including zero configurations,
  mixed and moving-joint chains, transformed dynamics, physical identities,
  degenerate coordinates, custom fields, analytical JVP/VJP recurrence guards,
  higher-order derivatives, and rollout gradients.
- Seven final fixed-basis pose/parameter-update cases, five overlapping the shared
  selection. The added pose cases compare cached and general integration for
  heterogeneous quadrature, moving joints, fixed/floating bases, boundaries,
  partial cells, coordinate directions, and interior abscissa directions.
- Four independent spatial-integral reference cases: fixed, sigmoid, Gaussian,
  and mixed fields.
- 18 native directional cases: nine CPU and nine CUDA.
- Four native recorded-gradient cases: fixed-root sigmoid and floating mixed/full
  spatial inertia, each on CPU and CUDA.
- Six shared pose cases run with JAX on CPU and on CUDA after the GPU pose change.
  Four CPU cases overlap the earlier selections; these add two CPU and six CUDA
  case/device selections. The checks include forward/reverse AD, analytical rules,
  arbitrary abscissae, floating bases, and lower-precision coordinate promotion.

The shared fixed-basis/general traversal comparison additionally checks prepared
inverse adjoints, local velocities, acceleration biases, and assembled dynamics.
The fixed-basis guard still rejects entry into general sampling/traversal.
All selected checks passed without skips. The opt-in GPU workflow also installs
the JAX CUDA extra and runs these shared JAX pose cases. These are targeted
regression results,
not a new claim that every repository test was run. The
[benchmark report](gvs-strain-benchmarks.md#jax-motion-preparation-and-tip-pose-optimization)
records the separate synchronized timing and numeric-output comparisons.

## Cached fixed-basis tip queries

The follow-up in `f9d59e09` and `128c95c2` adds coverage to the existing
`tests/systems/test_gvs.py`. The final implementation passes **33 selected
case/device checks**, without skips:

| Selection | CPU | CUDA |
| --- | ---: | ---: |
| Cached tips, general-integration parity, and length-dependent basis updates | 11 | 11 |
| Existing abscissa derivatives, tip/batched queries, and fixed-path isolation | 9 | — |
| Forward/reverse derivatives at zero configuration | 2 | — |

All six fixed-basis families are checked in both derivative modes. The reference
uses the general resampled integration and forward AD; the optimized query is
checked with joint configuration/abscissa JVPs, reverse gradients, mixed
configuration/abscissa derivatives, and second abscissa derivatives. Two
backward finite-difference step sizes independently check the endpoint slope.
The endpoint convention is the one-sided derivative approached from inside the
backbone. This corrects the half/zero slope that clipping could previously
produce; the old endpoint derivative is therefore not an equality reference.

The shared heterogeneous fixed/floating model checks now include nonzero
abscissa directions at the root, a segment boundary, and the tip. A separate
moving-tip check differentiates segment lengths through `with_params`, including
rotational basis scaling, and compares against full cached-cell integration.
A runtime callback verifies that exact scalar tip queries skip basis resampling,
while a nearby interior query still resamples. It covers heterogeneous quadrature
and both the summed-length and cumulative-endpoint tip representations.

Reproduce the targeted selection with:

```bash
JAX_PLATFORMS=cpu WARP_CACHE_PATH=/tmp/soromox-warp-validation \
  python -m pytest tests/systems/test_gvs.py \
  -k 'fixed_basis_tip or fixed_basis_pose_queries or scaled_compact_basis_tracks_dynamic_segment_length_updates'
```

Use `JAX_PLATFORMS=cuda,cpu` for the same CUDA selection. CUDA is the default
compute device; the runtime callback requires an available CPU device. The
opt-in GPU workflow runs this selection and asserts that the default device is
GPU. These local results do not imply that hosted GPU CI has run.

## Runtime-abscissa link reuse

The follow-up in `472746e7` extends the same shared cases to exercise runtime
abscissae explicitly. Each of the six fixed-basis families uses the same compiled
query for the exact tip and two interior positions. It checks ordinary pose
values as well as the primal returned during differentiation, joint configuration/
abscissa JVPs, reverse gradients, mixed derivatives, and second abscissa
derivatives in both derivative modes. The fixed/floating heterogeneous-chain
comparison includes every interior quadrature knot and points immediately on
either side. The general resampled traversal remains the independent execution
reference, with the earlier one-sided finite differences checking endpoint slopes.

The runtime cache guard covers one- and three-segment models on CPU and CUDA.
Exact scalar tips skip the entire partial-link calculation for single-segment
CPU models and all CUDA models. Multi-segment CPU models retain the preceding
path; all models skip basis resampling at exact tips. A nearby interior query
must resample. The guard includes heterogeneous quadrature and both public
representations of the whole-robot tip. Moving-length and zero-state checks
cover parameter updates, rotational scaling, and derivatives near zero rotation.

All **35 final selected case/device checks passed**, without skips: 12 targeted
CPU cases, the same 12 on CUDA, and 11 existing CPU regressions (nine kinematics
cases and one-segment forward/reverse zero-state differentiation). An earlier
broader run passed 37 cases, including zero-state kinematics, dynamics, and energy
derivatives for two and three segments, before the final path selection. These
are targeted local checks rather than a fresh run of the entire repository suite.

Use the cached-tip reproduction command above for the expanded 12-case selection.
The CPU and opt-in CUDA workflows already select these shared tests. The
[benchmark report](gvs-strain-benchmarks.md#runtime-abscissa-cpu-follow-up) records
before/after output comparisons for runtime poses and derivative products.
