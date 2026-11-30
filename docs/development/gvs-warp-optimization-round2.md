# Iterative Warp optimization experiments

This log records comparisons against the previous recursive implementation.
The [production report](gvs-recursive-production.md) and PR description compare
only the current recursive implementation against `origin/main`.

## Method

The first baseline is `caa6fb9f`. `8759c4bf` adds the accepted small-batch layout;
it is the reference for the later large-batch refinement. All trials use paired
public forward-dynamics calls on the RTX 5090, FP64, with distinct environment
states, three warmups and nine alternating synchronized samples of 30 changing
states. Compilation is excluded. Values are reference time / candidate time:
above 1× is faster; below 1× is slower. Differences around 1% were not treated as
reliable improvements. The 198-DOF case is floating-base with degree-seven
strain bases and full tip inertia; other models match the production report.

Each linked JSON contains samples, source hashes, numerical validation and
memory measurements. The reference is named explicitly because later trials
build on an accepted change. These are not comparisons with `origin/main`.

| Candidate | Reference | Batch | 24 DOFs | 54 DOFs | 96 DOFs | 136 DOFs | 198 DOFs | 288 DOFs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Force warp + larger blocks](benchmarks/warp-round2/gvs-r2-forcewarp-b1.json) | `caa6fb9f` | 1 | 1.073× | 1.109× | — | 1.052× | — | — |
| [Force warp + larger blocks](benchmarks/warp-round2/gvs-r2-forcewarp-b1024.json) | `caa6fb9f` | 1024 | 0.923× | 0.913× | 1.000× | 1.022× | — | 0.996× |
| [Combined velocity/gravity sweep](benchmarks/warp-round2/gvs-r2-combined-b1024.json) | `caa6fb9f` | 1024 | 0.795× | 0.834× | 0.842× | 0.925× | — | 0.928× |
| [Separate mass/force kernels](benchmarks/warp-round2/gvs-r2-split-b1.json) | `caa6fb9f` | 1 | 0.886× | 0.813× | 0.776× | 0.809× | — | 0.784× |
| [Separate mass/force kernels](benchmarks/warp-round2/gvs-r2-split-b1024.json) | `caa6fb9f` | 1024 | 0.896× | 0.966× | 1.030× | 1.167× | — | 1.177× |
| [Skip zero mass-column prefixes](benchmarks/warp-round2/gvs-r2-skip-b1024.json) | `caa6fb9f` | 1024 | 0.992× | 1.000× | 1.002× | 1.011× | — | 0.996× |
| [Replace division with counters](benchmarks/warp-round2/gvs-r2-counters-b1024.json) | `caa6fb9f` | 1024 | 0.998× | 1.006× | 1.000× | 1.000× | — | 1.000× |
| [Force warp using existing spare lanes](benchmarks/warp-round2/gvs-r2-adaptive-b1.json) | `caa6fb9f` | 1 | 1.074× | 0.992× | 0.989× | 1.049× | — | 0.997× |
| [Force warp using existing spare lanes](benchmarks/warp-round2/gvs-r2-adaptive-b64.json) | `caa6fb9f` | 64 | 1.050× | 1.007× | 0.991× | 1.044× | — | 0.993× |
| [Separate kernels at batch 256](benchmarks/warp-round2/gvs-r2-split-b256.json) | `8759c4bf` | 256 | — | — | — | 0.816× | — | 1.002× |
| [Separate kernels, floating/full](benchmarks/warp-round2/gvs-r2-split-full-b1024.json) | `8759c4bf` | 1024 | — | — | — | — | 1.090× | — |
| [Final selective dispatch](benchmarks/warp-round2/gvs-r2-hybrid-b1.json) | `8759c4bf` | 1 | 1.000× | — | — | 1.001× | — | — |
| [Final selective dispatch](benchmarks/warp-round2/gvs-r2-hybrid-b1024.json) | `8759c4bf` | 1024 | — | — | — | 1.166× | 1.091× | 1.179× |

## Decisions

1. **Rejected unconditional force-warp padding with larger default blocks.**
   Single-system calls improved, but 24/54 DOFs at batch 1024 became about
   8–10% slower. Increasing block size did not pay off generally.
2. **Rejected combining velocity and gravity into one thread/sweep.**
   Sharing traversal and tangents increased each thread's live state and all
   five large-batch cases regressed. The measurements establish the regression;
   they do not by themselves isolate register pressure as its cause.
3. **Rejected separate mass/force kernels as the general default.**
   Single-system latency regressed by 13–29%, and smaller large-batch cases
   also regressed. The 136/288-DOF throughput gains justified a later refinement.
4. **Rejected skipping inactive prefixes of mass-column histories.**
   It removed zero work and memory traffic, but measured gains were around 1%
   or less. The simpler complete-history behavior was retained.
5. **Rejected replacing per-node division/remainder with incremented counters.**
   All measured changes were within about 1%; no demonstrated benefit justified
   changing traversal state.
6. **Accepted force-warp separation using existing spare lanes for small
   homogeneous batches.** At most 64 worlds and at least `D + 32` block lanes
   select this layout. It improves the affected 24/136-DOF cases by about 4–7%
   without enlarging the block. Other tested cases were within about 1%.
   Packed descriptors retain the regular layout because their per-world arrays
   do not expose the total number of worlds in the launch.
7. **Accepted separate mass/force kernels only for large homogeneous batches
   and systems.** At least 1024 worlds and 128 DOFs select this path. Batch 256
   was rejected after a 22% regression on the mixed model. At batch 1024, the
   final path is 1.166× faster at 136 DOFs, 1.091× at 198 floating/full DOFs, and
   1.179× at 288 DOFs. The combined dispatch preserves the accepted small-batch
   latency. Mass columns use the configured cooperative block; force threads
   group the same force column across environments in 128-thread blocks.

Both retained changes alter scheduling, not the spatial equations or arithmetic
precision. All kernel dimensions remain runtime inputs. Other shapes use the
regular single-kernel column layout. These cutoffs were measured on one GPU;
they are not claimed optimal for every architecture or unmeasured GVS model.

All **51/51** trial comparisons pass the unchanged numerical tolerance
(relative L2 1e-7 or absolute RMS 1e-10, checked per environment at two states).
The final small- and large-batch trials have exactly the same executable buffer
allocation sizes as their reference. Extra compiled kernels can still affect
code/context memory; executable buffers do not measure those allocations.

## Profiling

Nsight Systems traces warmed CUDA graph nodes for ten evaluations inside the
NVTX `measure` range. These kernel timings are separate from complete-call
benchmark timings, and use the profiler helper's repeated states.

- 24 DOFs, batch 64: the chain kernel falls from **121.3 to
  100.0 µs**. Both use 128 registers/thread and zero local-memory bytes.
- 136 DOFs, batch 1024: total chain-kernel time changes from **5234.7
  to 3979.5 µs**; the latter sums the mass and force launches.
  The mass kernel uses 72 registers/thread, versus 128 for the combined kernel;
  the force kernel uses 128. Neither reports local-memory use.

[Kernel timings, register counts and launch sizes](benchmarks/warp-round2/profiles.json)
link to the corresponding [small reference](benchmarks/warp-round2/profile-baseline.csv),
[small retained](benchmarks/warp-round2/profile-retained.csv),
[large reference](benchmarks/warp-round2/profile-large-baseline.csv) and
[large retained](benchmarks/warp-round2/profile-large-retained.csv) summaries.

## Reproducing rejected trials

The patches reproduce the measured source hashes and were checked by applying
them to fresh copies of their references:

- Against `caa6fb9f`: [force-warp padding](benchmarks/warp-round2/forcewarp.patch),
  [combined forces](benchmarks/warp-round2/combined.patch),
  [unconditional split kernels](benchmarks/warp-round2/split.patch),
  [zero-prefix skipping](benchmarks/warp-round2/skip.patch),
  [counter indexing](benchmarks/warp-round2/counters.patch), and
  [small-batch layout trial](benchmarks/warp-round2/adaptive.patch).
- Against `8759c4bf`: [final selective dispatch](benchmarks/warp-round2/hybrid.patch).

Apply with `git apply --unidiff-zero <patch>` in an isolated checkout of the
specified reference. Use the benchmark scripts from this PR so the additional
`wide_full` model is available. Run `benchmark_gvs_production.py --paired` from
that candidate checkout with the row's reference source tree passed through
`--baseline-root`, and the recorded case/batch/sample settings. The small-batch
trial patch predates the final homogeneous-only guard; the final production
source includes that guard to keep packed-world scheduling unchanged.
