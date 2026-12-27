# Kinematics and dynamics

Use [Model Runtime](execution/runtime.md) to choose a backend and prepare
your worlds. Call `run.explain("forward_dynamics")` to check support for a
specific operation. An unsupported layout raises `UnsupportedQueryError`
before numerical work begins.

## Serial kinematics

JAX and Warp evaluate poses and Jacobians along chains of fixed, revolute
and prismatic joints. Each joint composes its parent transform, relative
motion and inverse child transform. Combine rigid bodies, rigid backbones
and Legendre strain fields of different orders. Use `fraction` for a material
point that follows length edits and `s` for a distance in meters.

Start with the [two rods connected by a hinge](modeling/links-and-joints.md#connect-two-rods-with-a-hinge).
Run that example to define `arm`, `upper` and `lower`. Give the upper rod two
constant strain cells and the lower rod a quadratic strain field. Sample
three points on the lower rod in each world.

```python
import soromox.model as smx

model = arm.build(spatial_discretization={
    upper: smx.GVS.legendre(order=0, cells=2, strain_components=("kappa_z",)),
    lower: smx.GVS.legendre(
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
target = lower.frame(fraction=((0.0, 0.4, 1.0),))
assert run.forward_kinematics(params, state, target).shape == (2, 3, 4, 4)
assert run.jacobian(params, state, target).shape == (2, 3, 6, 9)
```

Each pose maps local points to world coordinates. The Jacobian maps
`state.v` to angular velocity followed by the frame origin's linear velocity,
both in world axes. Its nine columns correspond to two upper rod strain
coefficients, the joint angle and six lower rod strain coefficients.
Increase the integration intervals to check convergence for varying strain.

## Dynamics

The initial dynamics operations support two layouts.

- A fixed rod with one constant strain cell and a solid rectangular cross
  section. Choose any subset of the six strain components.
- A rigid serial chain with two revolute joints. The first joint connects the
  parent link to the world. The second connects the child link to the unrotated
  tip of the parent link. Express the second joint position in the parent link frame.

Both layouts use identity joint mounts. You can attach extra inertia to a
material frame on the rod or to either anchor of a moving joint.

For the second layout, run [Build a compliant arm](modeling/links-and-joints.md#build-a-compliant-arm)
to define `compliant_arm`. Prepare two worlds for this model.

=== "JAX"

    ```python
    run = compliant_arm.build().prepare(backend="jax", device="cpu", num_worlds=2)
    ```

=== "Warp"

    ```python
    run = compliant_arm.build().prepare(backend="warp", device="cpu", num_worlds=2)
    ```

```python
params = run.parameters()
state = run.state(params)
terms = run.dynamics_terms(params, state)
acceleration, status = run.forward_dynamics(params, state, errors="return")
status.raise_if_failed()
effort = run.inverse_dynamics(params, state, acceleration)
```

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

## Combine a rotary stage and a rod in Warp

Two revolute joints can model a rotary stage. The first joint spins a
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

Use the stage in worlds 0 and 2 and a fixed rod with six velocity
coordinates in world 1. For different velocity counts, pass `acceleration` or
`external_force` as a dictionary keyed by model. Each array has one row or
one row per local world.

```python
import warp as wp
from soromox import ModelRuntime

backbone = smx.LinkSpec(
    "backbone", length=0.20, density=1050.0,
    cross_section=smx.CrossSection.rectangular(width=0.02, height=0.01),
    material=smx.IsotropicMaterial(young_modulus=2e6, poisson_ratio=0.45),
)
rod = smx.ModelSpec(backbone).build(spatial_discretization=smx.GVS.legendre(order=0))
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
