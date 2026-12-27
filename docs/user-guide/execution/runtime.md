# Model runtime

A built model defines coordinate order. Prepare it once to choose precision,
device and world count. Preparation selects one numerical library. Each query
checks support for every world before launching any work.

=== "JAX"

    ```python
    run = model.prepare(backend="jax", device="cpu", num_worlds=2)
    ```

=== "Warp"

    ```python
    run = model.prepare(backend="warp", device="cpu", num_worlds=2)
    ```

Omit the device for the library default. Use `cuda:0` for the first GPU.
The default precision is `float32`. Enable `jax_enable_x64` in JAX before
requesting `dtype="float64"`.

Use `run.explain("forward_kinematics")` to inspect support and
`run.query("forward_kinematics")` to obtain the operation. A cached query accepts
the same arguments as the corresponding runtime method. For example,
`run.query("forward_kinematics")(params, state, target=rod.tip)` gives the
same pose as `run.forward_kinematics(params, state, target=rod.tip)`. Unsupported
operations raise `UnsupportedQueryError`, including branches and closures.
See [Kinematics and Dynamics](../kinematics-and-dynamics.md) for frame
selection, Jacobian shapes and the signs of generalized forces.

## Sample rod cross sections

For a rod with a uniform circular, elliptical or rectangular cross section,
sample the outer boundary directly on the runtime device.

```python
grid = rod.frame(fraction=((0.0, 0.25, 0.5, 0.75, 1.0),))
vertices = run.cross_section_contours(params, state, grid, points=32)
assert vertices.shape == (run.num_worlds, 5, 32, 3)
```

The last axis contains world coordinates in meters. Use a multiple of four
vertices, starting at positive local y for circles and ellipses or the
positive y and z corner for rectangles. A single frame such as `rod.tip`
gives shape `(W, points, 3)`. The runtime reuses the reference contour
and applies the current dimensions, angle and frame poses. For mixed
Warp worlds, pass a frame per model and read the result by model.

Use `run.forward_kinematics(params, state, grid)` for the material poses
alone, or pass a joint anchor for its pose. These queries work without a
viewer or time integrator.

For repeated evaluation at the same frames, bind the operation outside the
loop. Return diagnostics on the device and check them when reading the results.

=== "JAX"

    ```python
    import jax

    @jax.jit
    def sample(params, state):
        return run.cross_section_contours(params, state, grid, errors="return")

    vertices, status = sample(params, state)
    status.raise_if_failed()
    ```

=== "Warp"

    ```python
    sample = run.query("cross_section_contours")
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

    run = model.prepare(backend="jax", device="cpu", num_worlds=2)
    params = run.parameters()
    shared = params.at[rod].set(density=jnp.array([1050.0], dtype=jnp.float32))
    varied = shared.at.worlds([1])[rod].set(density=jnp.array([980.0], dtype=jnp.float32))
    ```

=== "Warp"

    ```python
    import warp as wp

    run = model.prepare(backend="warp", device="cpu", num_worlds=2)
    params = run.parameters()
    shared = params.at[rod].set(density=wp.array([1050.0], dtype=wp.float32, device="cpu"))
    varied = shared.at.worlds([1])[rod].set(density=wp.array([980.0], dtype=wp.float32, device="cpu"))
    ```

`run.state(varied)` initializes independent rows. Use `run.control()` for
zeros or pass commands by actuator name. An input leading dimension of one
shares the row. Omit the entity axis for a single handle. A tuple keeps it.
Only the world axis broadcasts.

Use `run.import_arrays(tree)` outside tracing for an independent copy.
With `copy=False`, the producer must support an exact alias. Keep shared
memory read only. Conversion across frameworks does not carry gradients.

## Mixed worlds on Warp

Use built models as keys. For a batch of two different mechanisms, world
IDs always refer to the original order.

```python
import warp as wp

from soromox import ModelRuntime

run = ModelRuntime.from_models([short, long, short], backend="warp", device="cpu")
params = run.parameters()
assert params[short].world_ids == (0, 2)
state = run.state(params)
state.world(2).assign(q=wp.zeros((1, short.num_generalized_coordinates), device="cpu"))
```

An in-place `assign` keeps the destination address. Promote shared
parameters through a functional update before changing only some rows.
Use `run.status()` for sticky device diagnostics. Clear reused buffers
explicitly with `status.clear()`.

For an example with different velocity counts, see
[Combine a rotary stage and a rod in Warp](../kinematics-and-dynamics.md#combine-a-rotary-stage-and-a-rod-in-warp).

## Reuse Warp buffers

A downstream solver can allocate outputs and temporary storage once per
operation. JAX rejects `workspace`, `out` and `status` buffers. For a pose or Jacobian, pass the same `target` to the allocation
functions and the query. Reuse a workspace sequentially on one stream.

```python
from soromox.execution.warp import api

run = model.prepare(backend="warp", device="cpu", num_worlds=2)
params = run.parameters()
state = run.state(params)
workspace = api.allocate_workspace(run, "dynamics_terms")
out = api.allocate_output(run, "dynamics_terms")
value, status = run.dynamics_terms(
    params, state, workspace=workspace, out=out, errors="return"
)
status.raise_if_failed()
assert value is out
assert value.inertia_matrix is out.inertia_matrix
```

Each call reads the current parameters, configuration `state.q` and velocity
`state.v`. Keep output storage separate from the input arrays. Warp accumulates
in double precision and writes the result in the runtime precision.

For mixed models, `api.layouts(run, "forward_dynamics")` reports each
model's output shape, ordered input fields and global `world_ids`.
`allocate_output` returns a dictionary keyed by model. Pass targets in the
same form for frame queries. Status rows always follow global world order.

## Replace Warp worlds between episodes

Use `params.at` or `assign` when only numerical values change. To replace a
mechanism or its spatial discretization, prepare the new model and use
global world IDs. In this example world 3 is the fourth world.

```python
replacement = edited_spec.build(spatial_discretization=edited_bases)
plan = run.plan_update({3: replacement})
requirements = plan.explain()
run, params, state, control = plan.apply(params, state, control)
usage = plan.explain()
```

Finish outstanding work and close recordings before applying the update.
New rows start from model defaults, including actuator memory, time and
commands. Surviving rows keep their physical fields and states. An update
that fails validation leaves the original runtime available. A successful
commit retires the old runtime, queries and continuations. Use the returned
operands for future calls. Raw array views can alias reused storage.

A group can shrink and later grow into its former capacity. Larger groups
allocate additional storage. The report counts retained and reused fields,
capacity overflows and mechanical workspaces. After an update, `program_hits`
and `program_builds` count reused and newly constructed derivative programs
on the current thread. Each linearization evaluates fresh numerical values. `storage_bytes` covers the
operand arrays. `staging_bytes` covers the staged copies and rollback
buffers for writes into reused storage.

Recreate integrators for the new runtime. If the committed plan reports
`recapture=False`, use `replay = plan.rebind(replay)` for a compatible
step graph. Pass the graph’s entry state to `plan.apply` along with its
bound parameters and commands. If a manual sequence leaves the accepted
state in a different buffer, capture a new graph from that state. The
integrator’s `capture` method always returns results to its entry buffer.
The transfer validates addresses and layouts. A change to the step method,
duration, world partition or spatial basis requires a fresh capture.
