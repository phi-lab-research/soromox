# GVS strain parameterization benchmarks

Measured on 2026-12-09 for the configuration-dependent strain interface PR. The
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
