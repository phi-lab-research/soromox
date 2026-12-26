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

Use `run.explain("forward_dynamics")` to check whether the selected backend
can evaluate your model. A query that requires an unsupported layout raises
`UnsupportedQueryError` before numerical work begins.

### Serial kinematics

JAX and Warp evaluate poses and Jacobians along chains of fixed, revolute
and prismatic joints. Each joint composes its parent transform, relative
motion and inverse child transform. Combine rigid bodies, rigid backbones
and Legendre strain fields of different orders. Use `fraction` for a material
point that follows length edits and `s` for a distance in meters.

For example, given two rod links `proximal` and `distal` connected by a
revolute joint in a fixed base `spec`, sample three sites in each world.

```python
import soromox.model as smx

model = spec.build(spatial_discretization={
    proximal: smx.GVS.legendre(order=0, cells=2, strain_components=("kappa_z",)),
    distal: smx.GVS.legendre(
        order=2, strain_components=("kappa_y", "kappa_z"),
        quadrature=smx.GaussLegendre(points=5, intervals=4),
    ),
})
```

=== "JAX"

    ```python
    run = model.prepare(backend="jax", device="cpu", num_worlds=2)
    ```

=== "Warp"

    ```python
    run = model.prepare(backend="warp", device="cpu", num_worlds=2)
    ```

```python
params = run.parameters()
state = run.state(params)
target = distal.frame(fraction=((0.0, 0.4, 1.0),))
assert run.forward_kinematics(params, state, target).shape == (2, 3, 4, 4)
assert run.jacobian(params, state, target).shape == (2, 3, 6, 9)
```

Spatial velocity has six components. The nine columns correspond to the
two proximal strain coefficients, the joint angle and six distal coefficients.
Increase the integration intervals to check convergence for varying strain.

### Dynamics

The initial dynamics operations support two layouts.

- A fixed rod with one constant strain cell and a solid rectangular cross
  section. Choose any subset of the six strain components.
- A rigid serial chain with two revolute joints. The first joint connects the
  parent link to the world. The second connects the child link to the unrotated
  tip of the parent link. Express the second joint position in the parent link frame.

Both layouts use identity joint mounts. You can attach extra inertia to a
material frame on the rod or to either anchor of a moving joint.

```python
params = run.parameters()
state = run.state(params)
pose = run.forward_kinematics(params, state, model.spec.root.tip)
jac = run.jacobian(params, state, model.spec.root.tip)
terms = run.dynamics_terms(params, state)
acceleration, status = run.forward_dynamics(params, state, errors="return")
status.raise_if_failed()
effort = run.inverse_dynamics(params, state, acceleration)
```

Poses map local points to world coordinates. Jacobians give angular velocity
followed by the frame origin velocity in world axes.

### Force convention

For an unconstrained model the required generalized effort is
`tau = M @ a + Cv + G + P` in each world. Use `run.dynamics_terms(params, state)`
to assemble all four quantities together. Each field is also available as an
individual query, for example `run.gravity_force(params, state)`.

| Field and query | Meaning | Shape |
|---|---|---|
| `inertia_matrix` | Generalized inertia M | `(W, nv, nv)` |
| `coriolis_force` | Coriolis and centrifugal effort Cv | `(W, nv)` |
| `gravity_force` | Effort G needed to balance gravity | `(W, nv)` |
| `passive_force` | Effort P needed to balance rod elasticity, joint springs and damping | `(W, nv)` |

All forces use the ordering of `state.v`. The signs match the effort a
controller must supply. For example, when the mechanism is stationary,
`inverse_dynamics` at zero acceleration gives `G + P`. To hold the initial
pose of a stationary model with two worlds, supply one shared acceleration.
For low inertia coordinates, use double precision to reduce the effect of
rounding the holding load before the forward solve.

=== "JAX"

    ```python
    import jax.numpy as jnp

    zero = jnp.zeros_like(state.v[:1])
    hold = run.inverse_dynamics(params, state, acceleration=zero)
    acceleration = run.forward_dynamics(params, state, external_force=hold)
    ```

=== "Warp"

    ```python
    import warp as wp

    zero = wp.zeros((1, state.v.shape[1]), dtype=state.v.dtype, device=run.device)
    hold = run.inverse_dynamics(params, state, acceleration=zero)
    acceleration = run.forward_dynamics(params, state, external_force=hold)
    ```

`forward_dynamics` returns generalized accelerations. Pass actuator commands as
`control` and additional generalized effort as `external_force=`. This effort
defaults to zero and pairs with `state.v` in the power product. The equation
above uses `tau` for total applied effort. Loads and prescribed accelerations accept native
arrays of shape `(1, nv)` or `(W, nv)`. Passing nonempty actuator commands
currently raises `UnsupportedQueryError`.

For JAX transformations use `errors="return"` and keep diagnostics in the
auxiliary result. `DynamicsTerms` is a pytree with four array leaves.
A numerical failure marks all fields of the failed world with NaNs.
A singular inertia matrix can still be inspected and multiplied. Solving
for acceleration requires a nonsingular matrix.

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

## Combine a rotary stage and a rod in Warp

The same rigid serial chain can model a rotary stage. The first joint spins a
table about its center. A second joint turns a smaller platform 0.2 m along
the table’s local y axis. A tool sits 0.1 m from the second axis.

```python
import soromox.model as smx

table = smx.LinkSpec(
    "table", mass=1.0, com=(0, 0, 0),
    inertia_com=smx.diagonal_inertia(0.02, 0.02, 0.04), tip=(0, 0.2, 0),
)
turntable = smx.LinkSpec(
    "turntable", mass=0.5, com=(0, 0, 0),
    inertia_com=smx.diagonal_inertia(0.002, 0.002, 0.004), tip=(0.1, 0, 0),
)
spin = smx.JointSpec.revolute("spin", axis=(0, 0, 1))
index = smx.JointSpec.revolute("index", axis=(0, 0, 1))
chain = smx.ModelSpec(table, root_joint=spin).attach(
    turntable, parent=table.tip, joint=index,
).build()
```

Use the stage in worlds 0 and 2 and a built rod model `rod` with six velocity
coordinates in world 1. For different velocity counts, pass `acceleration` or
`external_force` as a dictionary keyed by model. Each array has one row or
one row per local world.

```python
import warp as wp
from soromox import ModelRuntime

run = ModelRuntime.from_models(
    [chain, rod, chain], backend="warp", device="cpu", dtype="float64"
)
params = run.parameters()
state = run.state(params)
desired = {
    chain: wp.zeros((2, 2), dtype=wp.float64, device="cpu"),
    rod: wp.zeros((1, 6), dtype=wp.float64, device="cpu"),
}
effort = run.inverse_dynamics(params, state, acceleration=desired)
acceleration = run.forward_dynamics(params, state, external_force=effort)
terms = run.dynamics_terms(params, state)
assert terms[chain].inertia_matrix.shape == (2, 2, 2)
```
