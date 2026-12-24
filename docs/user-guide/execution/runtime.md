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
`run.query("forward_kinematics")` to obtain the operation. Unsupported
operations raise `UnsupportedQueryError`, including branches and closures.
A pose has no time step dependency. A viewer can call
`GeometryRequest(layers=("centerline",)).bind(run)` from
`soromox.rendering.geometry` to check its requirements.

Eager queries raise `NumericalError` on a failed world. Pass
`errors="return"` to get the value and device status. Call
`status.raise_if_failed()` outside JAX transformations. Invalid arguments
and unavailable operations always fail during validation.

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

## Mechanical queries

JAX and Warp support a fixed rod with a solid rectangular cross section and one
constant strain cell, and a two-body arm with two revolute joints. Use identity
mounts and place the elbow on the unrotated upper tip. Attached inertias can
sit on a material frame or either joint anchor.

```python
params = run.parameters()
state = run.state(params)
pose = run.forward_kinematics(params, state, model.spec.root.tip)
jac = run.jacobian(params, state, model.spec.root.tip)
matrix = run.inertia(params, state)
acceleration, status = run.forward_dynamics(params, state, errors="return")
status.raise_if_failed()
```

Poses map local points to world coordinates. Jacobians give angular
velocity followed by the frame origin velocity in world axes. The acceleration
solves `M a = tau + gravity + joint_impedance - bias`. Here `gravity` is the
applied load and `joint_impedance` includes passive rod elasticity or joint
spring and damping forces. The default applied load is zero. Pass a native
`tau` with shape `(1, nv)` or `(W, nv)` to supply generalized forces.
Nonempty command projection requires actuator support in a subsequent PR.

For JAX transformations use `errors="return"` and keep diagnostics in the
auxiliary result. Each failed world returns NaNs. A valid neighboring world
still returns its computed result.

## Reuse Warp buffers

A downstream solver can allocate outputs and temporary storage once per
operation. For a pose or Jacobian, pass the same `target` to the allocation
functions and the query. Reuse a workspace sequentially on one stream.

```python
from soromox.execution.warp import api

run = model.prepare(backend="warp", device="cpu", num_worlds=2)
params = run.parameters()
state = run.state(params)
workspace = api.allocate_workspace(run, "forward_dynamics")
out = api.allocate_output(run, "forward_dynamics")
value, status = run.forward_dynamics(
    params, state, workspace=workspace, out=out, errors="return"
)
status.raise_if_failed()
assert value is out
```

Each call reads the current parameters, configuration `state.q` and velocity
`state.v`. Keep output storage separate from the input arrays. Warp accumulates
in double precision and writes the result in the runtime precision.

For mixed models, `api.layouts(run, "forward_dynamics")` reports each
model's output shape, ordered input fields and global `world_ids`.
`allocate_output` returns a dictionary keyed by model. Pass targets in the
same form for frame queries. Status rows always follow global world order.
