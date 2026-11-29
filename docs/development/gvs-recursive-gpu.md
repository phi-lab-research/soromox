# Batched JAX forward dynamics on GPU

This benchmark compares the existing JAX forward-dynamics implementation with
`soromox.systems.gvs.recursive.forward_dynamics` on an NVIDIA RTX 5090.
Only the full state derivative is measured: mass/velocity/gravity assembly,
actuation and passive forces, and the dense solve. There is no differentiation
or time integrator in this sweep. Both paths explicitly use JAX.

## Protocol

- Models: three homogeneous links (54 DOFs), eight homogeneous links (96 DOFs),
  six links with mixed bases and joints (136 DOFs), and 16 homogeneous links
  (288 DOFs). The models reuse the CPU benchmark generator.
- Batch sizes: 1, 64, 256, 1024. `jax.vmap` applies the scalar RHS to independent
  environments. Configurations and velocities differ between environments;
  the batch cannot collapse to a broadcast of one shared state evaluation.
- Both paths use FP64 and GPU-resident inputs. CPU fallback is an error.
- A fresh subprocess handles each model/batch pair. Persistent compilation
  caching is disabled; compilation is timed separately. Both implementations
  are compiled before timed execution and receive three warmups.
- Each measurement uses a compiled serial loop with 10 changing-state batch
  evaluations. Every output entry is accumulated and consumed. Nine repeats
  alternate implementation order and synchronize at the end of each loop.
  Reported times are median milliseconds per complete batch, excluding model
  construction, compilation, and host/device input transfers.
- The JSON also records synchronous Python API latency, per-environment time,
  environment RHS evaluations per second, all timing samples, interquartile ranges,
  compilation times, and XLA's compiled buffer estimates.
- Agreement is checked for every environment at both endpoints of the timed
  state sequence. Each state-derivative vector must satisfy
  `norm(error) <= 1e-10 * sqrt(state_size) + 1e-7 * norm(reference)`.
  Failed comparisons are retained; a failed pair also records the worst row's
  mass conditioning and dynamics-equation residuals.

## Shared GPU and memory budget

The GPU was shared with existing robot applications. Before the sweep, these
applications occupied approximately 12 GiB and the GPU reported about 11%
utilization. Their workloads were left running. Each result records GPU load
and memory before/after its worker and around the timing phase. Thus these
are measurements under shared load, not isolated-GPU performance guarantees.
Utilization samples are recent averages and may include benchmark work; they
do not isolate the competing applications' activity.
Alternating timing order and reporting all samples help expose variability;
small differences should be interpreted cautiously.

The card has 32,607 MiB of reported memory. Preallocation is disabled, and
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.40` bounds the benchmark allocator. Executables
whose estimated argument/output/temporary buffers exceed 11 GiB are skipped
and labeled, preserving headroom for the other applications and library
workspaces. XLA buffer estimates exclude some runtime/library/constant storage
and are not measurements of physical peak GPU memory.

## Reproduce

```bash
PYTHONPATH=src JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40 \
python tools/benchmarks/benchmark_gvs_recursive_gpu.py \
  --iterations 10 --repeats 9 \
  --output docs/development/benchmarks/gvs_recursive_gpu_forward.json
```

Use `--resume` to skip completed model/batch pairs with identical source hashes
and settings. The raw results record the source revision/hashes, Python/JAX/
jaxlib versions, GPU model and driver, and allocator settings. GPU access is
required; on this host it is available outside the filesystem sandbox.

## Results

The main sweep completed all 16 model/batch pairs, with no memory-budget skips.
For batches of 64–1024, the measured recursive speedups range from **1.08× to
1.86×**. The largest gain is the 288-DOF model at batch 1024: **241.7 ms →
130.2 ms**, or about **7,865 recursive environment RHS evaluations/s**.

Batch-one gains are less reliable. Main-run medians favor recursion by 1.02–1.18×,
but longer-loop checks range from **0.93× to 1.24×**. The mixed model's median
changes sign, and its timing intervals overlap in both runs. This does not support
a universal batch-one improvement or a robust 7% regression for that case.
Some batch-size trends are also non-monotonic under shared load, such as the
previous mixed-model runtime at batches 64 and 256. These measurements are not
an isolated-GPU scaling curve. Loop length and compilation/timing context also
differ between the main and follow-up runs, so the report retains both sets.

All **21 measured pairs** (16 main plus five follow-up checks) satisfy the declared
numerical criterion for every environment at both checked endpoints. The largest
relative vector-norm discrepancy is **4.45e-8**, below the `1e-7` threshold.
The numerical implementation was not changed during this evaluation. The two
paths both use JAX, FP64, and the shared GPU dense solve; Warp is outside the
scope of these measurements.

All times below are milliseconds per **complete batch**, measured inside the compiled loop. Speedup is previous / recursive; greater than one favors recursion.

| Model | DOFs | Batch | Previous (ms) | Recursive (ms) | Speedup | Recursive RHS env/s |
|---|---:|---:|---:|---:|---:|---:|
| 3 links | 54 | 1 | 1.852 | 1.804 | 1.03× | 554 |
| 3 links | 54 | 64 | 3.337 | 2.479 | 1.35× | 25,816 |
| 3 links | 54 | 256 | 4.573 | 4.241 | 1.08× | 60,360 |
| 3 links | 54 | 1024 | 15.398 | 13.279 | 1.16× | 77,113 |
| 8 links | 96 | 1 | 3.512 | 2.987 | 1.18× | 335 |
| 8 links | 96 | 64 | 6.697 | 4.779 | 1.40× | 13,391 |
| 8 links | 96 | 256 | 9.479 | 8.244 | 1.15× | 31,054 |
| 8 links | 96 | 1024 | 31.784 | 25.242 | 1.26× | 40,567 |
| 6 mixed links | 136 | 1 | 4.406 | 4.338 | 1.02× | 231 |
| 6 mixed links | 136 | 64 | 9.593 | 7.748 | 1.24× | 8,260 |
| 6 mixed links | 136 | 256 | 8.985 | 8.129 | 1.11× | 31,493 |
| 6 mixed links | 136 | 1024 | 34.065 | 27.027 | 1.26× | 37,887 |
| 16 links | 288 | 1 | 9.743 | 8.406 | 1.16× | 119 |
| 16 links | 288 | 64 | 26.331 | 18.568 | 1.42× | 3,447 |
| 16 links | 288 | 256 | 93.278 | 55.095 | 1.69× | 4,647 |
| 16 links | 288 | 1024 | 241.707 | 130.197 | 1.86× | 7,865 |

### Variability and synchronous API latency

Intervals are the 25th–75th percentiles of the nine loop measurements, not confidence intervals. Overlap does not prove equality, but warns against treating a small median difference as a robust gain.

| Model | Batch | Previous loop IQR (ms) | Recursive loop IQR (ms) | IQR overlap | Previous API (ms) | Recursive API (ms) |
|---|---:|---:|---:|---|---:|---:|
| 3 links | 1 | 1.616–1.940 | 1.659–1.965 | yes | 3.110 | 2.761 |
| 3 links | 64 | 3.179–3.513 | 2.338–2.535 | no | 4.109 | 3.342 |
| 3 links | 256 | 4.341–4.710 | 3.739–4.475 | yes | 4.390 | 4.210 |
| 3 links | 1024 | 14.736–15.663 | 12.496–13.431 | no | 17.273 | 13.853 |
| 8 links | 1 | 2.976–3.582 | 2.925–3.139 | yes | 4.104 | 3.959 |
| 8 links | 64 | 6.177–6.780 | 4.493–4.896 | no | 6.902 | 6.502 |
| 8 links | 256 | 9.461–9.642 | 7.891–8.514 | no | 11.547 | 9.094 |
| 8 links | 1024 | 31.643–32.569 | 24.617–25.348 | no | 32.330 | 26.185 |
| 6 mixed links | 1 | 4.322–4.587 | 4.302–4.503 | yes | 4.251 | 4.235 |
| 6 mixed links | 64 | 9.504–9.740 | 7.258–7.814 | no | 8.824 | 8.214 |
| 6 mixed links | 256 | 8.646–9.563 | 7.862–8.279 | no | 9.659 | 8.659 |
| 6 mixed links | 1024 | 33.676–35.343 | 26.027–27.835 | no | 34.489 | 26.793 |
| 16 links | 1 | 9.475–9.946 | 8.239–8.556 | no | 11.642 | 9.080 |
| 16 links | 64 | 25.176–27.026 | 17.656–18.813 | no | 25.447 | 20.371 |
| 16 links | 256 | 92.868–94.657 | 53.972–55.330 | no | 94.935 | 57.703 |
| 16 links | 1024 | 237.466–242.039 | 129.631–130.543 | no | 240.457 | 130.051 |

### Compiled buffer estimates

These describe one batched RHS executable; the raw results also include the loop executable. They are not physical peak-memory measurements.

| Model | Batch | Previous (MiB) | Recursive (MiB) |
|---|---:|---:|---:|
| 3 links | 1 | 0.18 | 32.09 |
| 3 links | 64 | 37.84 | 37.06 |
| 3 links | 256 | 67.17 | 60.95 |
| 3 links | 1024 | 175.47 | 185.57 |
| 8 links | 1 | 0.34 | 32.26 |
| 8 links | 64 | 41.97 | 42.11 |
| 8 links | 256 | 97.34 | 120.92 |
| 8 links | 1024 | 335.04 | 483.67 |
| 6 mixed links | 1 | 0.71 | 32.66 |
| 6 mixed links | 64 | 47.72 | 78.63 |
| 6 mixed links | 256 | 182.43 | 262.72 |
| 6 mixed links | 1024 | 723.63 | 862.33 |
| 16 links | 1 | 2.12 | 34.52 |
| 16 links | 64 | 134.23 | 227.00 |
| 16 links | 256 | 536.89 | 907.98 |
| 16 links | 1024 | 2147.50 | 3631.88 |

### Numerical agreement

16 of 16 completed pairs pass the declared comparison criterion at both endpoints for every environment.

| Model | Batch | Maximum relative L2 error | Maximum absolute component error |
|---|---:|---:|---:|
| 3 links | 1 | 8.76e-12 | 1.47e-05 |
| 3 links | 64 | 1.42e-11 | 3.31e-05 |
| 3 links | 256 | 1.46e-11 | 3.35e-05 |
| 3 links | 1024 | 1.64e-11 | 3.39e-05 |
| 8 links | 1 | 2.48e-10 | 1.32e-04 |
| 8 links | 64 | 2.88e-10 | 1.67e-04 |
| 8 links | 256 | 3.15e-10 | 1.90e-04 |
| 8 links | 1024 | 3.80e-10 | 2.59e-04 |
| 6 mixed links | 1 | 1.25e-08 | 1.03e-01 |
| 6 mixed links | 64 | 3.19e-08 | 2.75e-01 |
| 6 mixed links | 256 | 4.06e-08 | 3.80e-01 |
| 6 mixed links | 1024 | 4.45e-08 | 4.22e-01 |
| 16 links | 1 | 2.56e-09 | 1.19e-02 |
| 16 links | 64 | 4.70e-09 | 2.62e-02 |
| 16 links | 256 | 5.33e-09 | 3.38e-02 |
| 16 links | 1024 | 5.33e-09 | 3.38e-02 |

This is agreement between implementations, not an independent accuracy reference or a trajectory comparison.

### Longer-loop checks

Selected cases were repeated with 50 evaluations per loop and 15 timing repeats because the initial timing intervals overlapped or the batch-one results were sensitive to shared GPU load. These checks keep the same models, numerical functions, and initial batch states but change the loop length and timing window; they are reported separately rather than substituted into the main grid.

| Model | Batch | Previous (ms) | Recursive (ms) | Speedup | Previous IQR (ms) | Recursive IQR (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 3 links | 1 | 2.366 | 1.909 | 1.24× | 2.086–2.583 | 1.698–2.292 |
| 8 links | 1 | 4.535 | 3.700 | 1.23× | 4.496–4.644 | 3.600–3.901 |
| 6 mixed links | 1 | 3.198 | 3.435 | 0.93× | 3.003–3.563 | 2.965–3.569 |
| 16 links | 1 | 8.040 | 6.699 | 1.20× | 7.796–8.119 | 6.555–6.890 |
| 3 links | 256 | 4.082 | 3.208 | 1.27× | 3.816–4.126 | 3.034–3.485 |

[Longer-loop raw results](benchmarks/gvs_recursive_gpu_forward_repeat.json). Reproduce using the same environment as above:

```bash
PYTHONPATH=src JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40 \
python tools/benchmarks/benchmark_gvs_recursive_gpu.py --batches 1 \
  --iterations 50 --repeats 15 \
  --output docs/development/benchmarks/gvs_recursive_gpu_forward_repeat.json
PYTHONPATH=src JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40 \
python tools/benchmarks/benchmark_gvs_recursive_gpu.py --cases three_links --batches 256 \
  --iterations 50 --repeats 15 --resume \
  --output docs/development/benchmarks/gvs_recursive_gpu_forward_repeat.json
```

[Main raw results](benchmarks/gvs_recursive_gpu_forward.json) include every timing sample, GPU load snapshots, source hashes, compilation times, and validation errors.

Validation also checked the recorded source hashes, GPU device, all timing medians,
requested batch coverage, and compiled-buffer budgets. Ruff lint and formatting
checks passed for the benchmark tool.
