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
  five quadrature points per segment. These are small representative layouts;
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

The shared Warp test suites additionally passed all 11 selected CUDA directional
and recorded graph replay cases on the RTX 5090 (50 deselected). Graph replay
checks update state and field parameters and compare values and gradients with
fresh Tape evaluation.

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
