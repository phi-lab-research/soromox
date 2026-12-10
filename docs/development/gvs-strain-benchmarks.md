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
- All models have fixed roots/joints, 0.2 m circular links, 0.02 m radii, density
  1000 kg/m³, Young's/shear moduli 2000/1000 Pa, damping coefficient 0.01, and
  five quadrature points per segment in the original measurements. The matched
  comparison below additionally measures nine points. These are small representative layouts;
  the measurements do not establish a bound for all model sizes or quadrature choices.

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
All fields use the canonical physical-material interface. The recorded source
revision precedes the public-name cleanup to `FixedBasisStrainParameterization`,
`SigmoidStrainParameterization`, `GaussianPulseStrainParameterization`, and
`SumStrainParameterization`; that cleanup changes names/imports only.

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
| 1 | 5 | 0.20777 | 0.67776 (3.26×) | 0.70531 (3.39×) | 0.69392 (3.34×) |
| 4 | 5 | 1.07946 | 3.60782 (3.34×) | 3.58182 (3.32×) | 3.41499 (3.16×) |
| 1 | 9 | 0.35701 | 1.25178 (3.51×) | 1.24409 (3.48×) | 1.27766 (3.58×) |
| 4 | 9 | 1.85284 | 6.65115 (3.59×) | 6.53810 (3.53×) | 6.38280 (3.44×) |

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
| 1 | 5 | 0.03442 | 0.08858 (2.57×) | 0.08931 (2.59×) | 0.10541 (3.06×) |
| 4 | 5 | 0.07898 | 0.49008 (6.21×) | 0.48671 (6.16×) | 0.49195 (6.23×) |
| 1 | 9 | 0.03944 | 0.17816 (4.52×) | 0.17504 (4.44×) | 0.21702 (5.50×) |
| 4 | 9 | 0.11101 | 0.80645 (7.26×) | 0.79785 (7.19×) | 0.82400 (7.42×) |

### JAX CPU tip pose, one state

Pose at the backbone tip.

| Segments | Gauss points/segment | Fixed Legendre | Sigmoid | Gaussian | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.01842 | 0.00943 (0.51×) | 0.00990 (0.54×) | 0.01281 (0.70×) |
| 4 | 5 | 0.04542 | 0.02103 (0.46×) | 0.02129 (0.47×) | 0.03420 (0.75×) |
| 1 | 9 | 0.02374 | 0.01083 (0.46×) | 0.01098 (0.46×) | 0.01560 (0.66×) |
| 4 | 9 | 0.05375 | 0.02724 (0.51×) | 0.02697 (0.50×) | 0.04620 (0.86×) |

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
