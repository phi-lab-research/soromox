# Model runtime

A built model defines coordinate order. Prepare it once to choose precision,
device and world count. Preparation selects one numerical library. Each query
checks support for every world before launching any work.

=== "JAX"

    ```python
    runtime = model.prepare(backend="jax", device="cpu", num_worlds=2)
    ```

=== "Warp"

    ```python
    runtime = model.prepare(backend="warp", device="cpu", num_worlds=2)
    ```

Omit the device for the library default. Use `cuda:0` for the first GPU.
The default precision is `float32`. Enable `jax_enable_x64` in JAX before
requesting `dtype="float64"`.

On Warp CPU, `model.prepare(..., num_threads=8)` limits parallel execution
to eight workers. The same option is available on `ModelRuntime.from_models`.
By default, Warp mechanics uses the CPUs available to the process, up to
one worker per world. Read the effective limit from `runtime.num_threads`.
Set `num_threads=1` to run inline, for example when the application already
runs simulations in parallel. Omit the option on JAX and CUDA.

Forward dynamics with either solver, inverse dynamics, inertia products and
frame queries split independent worlds among workers. During a CPU rollout,
each worker advances its worlds through all requested steps. Reuse the
integrator on the same calling thread to amortize graph recording. Warp
records rollouts with and without explicit controls separately on first use.
Changing values or the number of steps reuses the corresponding recording.

Warp records CPU graphs across the whole process. SoRoMoX coordinates
recording between CPU rollouts and lets prepared rollouts run concurrently.
Schedule unrelated Warp CPU work outside the first recording of each variant.

JAX batches worlds with `vmap`. XLA schedules the compiled computation on
CPU. To limit the CPUs available to JAX on Linux, set the process affinity
before startup, for example with `taskset -c 0-7 python simulate.py` on a
machine where CPUs 0 through 7 are available. This applies to the whole
process.

### Split JAX worlds across CPUs

For independent worlds, you can give JAX a one-dimensional device mesh
named `world`. Set `JAX_NUM_CPU_DEVICES=4` before starting Python to try four
logical CPU devices. They share the CPUs available to the process. XLA
schedules worker threads independently.

```python
import jax

cpus = jax.local_devices(backend="cpu")
mesh = jax.make_mesh((len(cpus),), ("world",), devices=cpus)
runtime = model.prepare(backend="jax", device=mesh, num_worlds=256)
```

Fixed step rollouts distribute worlds for the whole interval. Compiled
mechanics queries also partition the batch when the world count divides
evenly across devices. Shared inputs stay replicated. Compare warmed timings
with `device="cpu"` using the same CPU affinity and call
`jax.block_until_ready` on the result before stopping the timer.

### Evaluate a query

Call `runtime.forward_kinematics(params, state, target=rod.tip)` directly to
evaluate the tip pose. For repeated calls, you can bind the same operation
with `runtime.query("forward_kinematics")`. Use `runtime.explain("forward_kinematics")`
to inspect backend support.

JAX and Warp compute [frame poses](../kinematics-and-dynamics.md#kinematics-of-chains-and-trees)
from the configuration you supply. For a [closed mechanism](../modeling/index.md),
use `state = runtime.project_state(params, guess)` if the initial guess violates
a point or weld closure. Projection applies up to eight position corrections,
then projects velocity at the corrected pose. Override the limit and absolute
row tolerance with `runtime.project_state(params, guess, max_iterations=12, tolerance=1e-8)`.
The default tolerance is 1e-11 for float64 and 3e-5 for float32, in each row's
units. Use `errors="return"` to inspect failures per world.

## Sample rod cross sections

For a rod with a uniform circular, elliptical or rectangular cross section,
sample the outer boundary directly on the runtime device.

```python
grid = rod.frame(fraction=((0.0, 0.25, 0.5, 0.75, 1.0),))
vertices = runtime.cross_section_contours(params, state, grid, points=32)
assert vertices.shape == (runtime.num_worlds, 5, 32, 3)
```

The last axis contains world coordinates in meters. Use a multiple of four
vertices, starting at positive local y for circles and ellipses or the
positive y and z corner for rectangles. A single frame such as `rod.tip`
gives shape `(W, points, 3)`. The runtime reuses the reference contour
and applies the current dimensions, angle and frame poses. For mixed
Warp worlds, pass a frame per model and read the result by model.

Use `runtime.forward_kinematics(params, state, grid)` for the material poses
alone, or pass a joint anchor for its pose. These queries work without a
viewer or time integrator.

For repeated evaluation at the same frames, bind the operation outside the
loop. Return diagnostics on the device and check them when reading the results.

=== "JAX"

    ```python
    import jax

    @jax.jit
    def sample(params, state):
        return runtime.cross_section_contours(params, state, grid, errors="return")

    vertices, status = sample(params, state)
    status.raise_if_failed()
    ```

=== "Warp"

    ```python
    sample = runtime.query("cross_section_contours")
    vertices, status = sample(params, state, grid, errors="return")
    status.raise_if_failed()
    ```

For repeated time steps, see [JAX JIT and Warp CUDA graphs](jit-and-cuda-graphs.md)
for a comparison of compiled calls and replay with fixed buffers.

## Diagnostics

Eager queries raise `NumericalError` on a failed world. Pass
`errors="return"` to get the value and device status. Call
`status.raise_if_failed()` outside JAX transformations. Invalid arguments
and unavailable operations always fail during validation.

`status.operation` identifies the first failing operation in each world.
Read it when `status.code` is nonzero. Both backends use the same ID
ranges, independent of the order in which queries appear in the API.

| IDs | Operations |
|---|---|
| 100–199 | Kinematics, including strain |
| 200–299 | System matrices |
| 300–399 | Generalized forces |
| 400–499 | Energies |
| 500–599 | Combined dynamics terms, inverse and forward dynamics |
| 600–699 | Actuation |
| 700–799 | Integration |

## Prepare data

For a model with a rod handle `rod`, make a shared density and replace the
second world. The original parameter container keeps its shared row.

=== "JAX"

    ```python
    import jax.numpy as jnp

    runtime = model.prepare(backend="jax", device="cpu", num_worlds=2)
    params = runtime.parameters()
    shared = params.at[rod].set(density=jnp.array([1050.0], dtype=jnp.float32))
    varied = shared.at.worlds([1])[rod].set(density=jnp.array([980.0], dtype=jnp.float32))
    ```

=== "Warp"

    ```python
    import warp as wp

    runtime = model.prepare(backend="warp", device="cpu", num_worlds=2)
    params = runtime.parameters()
    shared = params.at[rod].set(density=wp.array([1050.0], dtype=wp.float32, device="cpu"))
    varied = shared.at.worlds([1])[rod].set(density=wp.array([980.0], dtype=wp.float32, device="cpu"))
    ```

`runtime.state(varied)` initializes independent rows. Use `runtime.control()` for
zeros or pass commands by actuator name. An input leading dimension of one
shares the row. Omit the entity axis for a single handle. A tuple keeps it.
Only the world axis broadcasts.

Use `runtime.import_arrays(tree)` outside tracing for an independent copy.
With `copy=False`, the producer must support an exact alias. Keep shared
memory read only. Conversion across frameworks does not carry gradients.

## Mixed worlds on Warp

Use built models as keys. For a batch of two different mechanisms, world
IDs always refer to the original order.

```python
import warp as wp

from soromox import ModelRuntime

runtime = ModelRuntime.from_models([short, long, short], backend="warp", device="cpu")
params = runtime.parameters()
assert params[short].world_ids == (0, 2)
state = runtime.state(params)
state.world(2).assign(q=wp.zeros((1, short.num_generalized_coordinates), device="cpu"))
```

An in-place `assign` keeps the destination address. Promote shared
parameters through a functional update before changing only some rows.
Use `runtime.status()` for sticky device diagnostics. Clear reused buffers
explicitly with `status.clear()`.

For an example with different velocity counts, see
[Combine a rotary stage and a rod in Warp](../kinematics-and-dynamics.md#combine-a-rotary-stage-and-a-rod-in-warp).

## Reuse Warp buffers

A downstream solver can allocate outputs and temporary storage once per
operation. JAX rejects `workspace`, `out` and `status` buffers. For a pose or Jacobian, pass the same `target` to the allocation
functions and the query. Reuse a workspace sequentially on one stream.

```python
from soromox.execution.warp import api

runtime = model.prepare(backend="warp", device="cpu", num_worlds=2)
params = runtime.parameters()
state = runtime.state(params)
workspace = api.allocate_workspace(runtime, "dynamics_terms")
out = api.allocate_output(runtime, "dynamics_terms")
value, status = runtime.dynamics_terms(
    params, state, workspace=workspace, out=out, errors="return"
)
status.raise_if_failed()
assert value is out
assert value.inertia_matrix is out.inertia_matrix
```

Each call reads the current parameters, configuration `state.q` and velocity
`state.v`. Keep output storage separate from the input arrays. Warp accumulates
in double precision and writes the result in the runtime precision.

For mixed models, `api.layouts(runtime, "forward_dynamics")` reports each
model's output shape, ordered input fields and global `world_ids`.
`allocate_output` returns a dictionary keyed by model. Pass targets in the
same form for frame queries. Status rows always follow global world order.

## Changing models in selected worlds

Choose the operation based on what changes.

| Change | Operation |
| --- | --- |
| Material properties or dimensions | Update `params` with `params.at` or `assign` |
| Initial configuration or velocity | Update `state` |
| Actuator commands | Update `control` |
| Mechanism topology or spatial discretization | Call `runtime.replace_models()` on Warp |

Finish pending work and close linearizations first. Pass a mapping from
global world IDs to built models. This example changes the model in world 3,
the fourth world in the batch.

```python
replacement = edited_spec.build(spatial_discretization=edited_bases)
result = runtime.replace_models({3: replacement}, params, state, control)
runtime, params = result.runtime, result.params
state, control = result.state, result.control
print(result.stats.reused_fields, result.stats.allocated_bytes)
```

All worlds keep their global IDs. Selected worlds start from model defaults,
including time, actuator memory and commands. Other worlds retain their
parameters, states and commands.
Use those IDs to update any external controller state. Returning a world to a
previous model restores its original mounting coordinates. If the model specifies
one mount per world, supply a new build to assign it to different world IDs.
JAX raises `UnsupportedQueryError` for model replacement.

A failed replacement leaves the original runtime usable. Success retires its
bindings. Use the returned operands and recreate integrators on the new runtime.
Old array views can still alias reused storage.

`result.stats` records storage and workspace reuse at replacement time.
A group can shrink and later grow into its original capacity. Larger groups
need new allocations. `storage_bytes` includes the full capacity of retained buffers,
`allocated_bytes` counts newly allocated output fields in bytes and
`staging_bytes` covers staged writes and rollback copies.

### Warm up Warp kernels

Before evaluating many designs, use a representative runtime for each solver,
precision and type of mechanism. Include a batch with multiple models sharing
a layout if you plan to use packed steps.

```python
from soromox.execution.warp import api

for representative in representative_runtimes:
    api.warmup_kernels(representative.integrator(smx.SemiImplicitEuler(), dt=0.001))
```

Warmup runs a step from model defaults in private buffers and prepares the
row transfer kernel. It moves compilation work ahead of the first edit.
A new kernel family can still trigger compilation. Capture the CUDA graph
with the actual inputs after warmup.

### Reuse a captured step sequence

Pass the original graph's parameters, entry state and control to
`replace_models`. For the [three step example](jit-and-cuda-graphs.md),
keep the same integration method, step duration and stream.

```python
if result.can_rebind_graph(graph):
    graph = result.rebind_graph(graph)
else:
    status = runtime.status()
    solver = runtime.integrator(smx.RK4(), dt=0.001)
    graph = solver.capture(params, state, control, steps=3, status=status)

graph.launch()
status.raise_if_failed()
```

Rebinding checks the graph's step sequence, world grouping, layouts, stream
and buffer addresses. It retains the original status buffers. Compatible
layouts share packed steps and can retain mechanical workspaces across edits
to other layouts. Capture a new graph when the world grouping, method or
step duration changes, or when a manually bound sequence leaves the accepted
state in a different buffer.
