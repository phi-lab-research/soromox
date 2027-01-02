# Kinematics and dynamics

Use [Model Runtime](execution/runtime.md) to choose a backend and prepare
your worlds. Call `runtime.explain("forward_dynamics")` to check support for a
specific operation. An unsupported layout raises `UnsupportedQueryError`
before numerical work begins.

## Kinematics of chains and trees

JAX and Warp evaluate poses and Jacobians on open trees with fixed,
revolute, prismatic, screw and [compound joints](modeling/links-and-joints.md#combine-joint-motions).
Each joint composes its parent transform, relative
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
    runtime = model.prepare(backend="jax", device="cpu", num_worlds=2)
    ```

=== "Warp"

    ```python
    runtime = model.prepare(backend="warp", device="cpu", num_worlds=2)
    ```

```python
params = runtime.parameters()
state = runtime.state(params)
target = lower.frame(fraction=((0.0, 0.4, 1.0),))
assert runtime.forward_kinematics(params, state, target).shape == (2, 3, 4, 4)
assert runtime.jacobian(params, state, target).shape == (2, 3, 6, 9)
assert runtime.strain(params, state, target).shape == (2, 3, 6)
```

Each pose maps local points to world coordinates. The Jacobian maps
`state.v` to angular velocity followed by the frame origin's linear velocity,
both in world axes. Its nine columns correspond to two upper rod strain
coefficients, the joint angle and six lower rod strain coefficients.
Increase the integration intervals to check convergence for varying strain.

On a tree the Jacobian still has one column for every velocity in the model.
In the [two-finger example](modeling/selections.md#follow-a-branch),
`runtime.jacobian(params, state, right.tip)` has seven columns. Column 3 is
zero because bending the left finger alone cannot move the right tip.

Strain uses the same frame argument at a rod base, tip or grid of material
fractions. It includes the reference strain. The first three components are
angular strain in rad/m and the last three are dimensionless translational
strain in material axes. Use a frame per model for mixed Warp worlds.

### Frame motion

Use `runtime.jacobian(params, state, target, expressed_in="local")` for angular
and linear velocity in the moving frame. The origin stays at the selected
point. `runtime.jacobian_time_derivative(params, state, target)` differentiates
the velocity map along the current motion. It accepts the same choice of
axes and requires all worlds to share one model. Warp requires shared sample locations
for this derivative.

A frame can accelerate even when all generalized accelerations are zero.
This contribution is the **bias acceleration**. For example, the tip of a
rigid link rotating at constant speed accelerates toward the joint.
In world axes, the product of the Jacobian time derivative and `state.v`
gives this contribution. For arbitrary generalized acceleration `a`, add
the product of the Jacobian and `a` to obtain the full frame acceleration.

Declare `strain_plane="xy"` on a link to limit strain to bending about z
and translation along x and y. An intrinsic twist violates that declaration.
A rotating parent can still take the link out of the world xy plane.
The solver carries its spatial inertia and reactions through the parent.
Inspect `runtime.query("dynamics_terms").explain()["links"]` for the local
motion of each link. A constant basis uses one exponential per clipped
cell. A rigid backbone combines its distributed inertia at its base and
retains the original material frames.

## Generalized coordinates and velocities

In array shapes, `nq` is the number of stored coordinates in `state.q`
and `nv` is the number of generalized velocities in `state.v`. Read the
counts from the model for each group of worlds.

```python
num_coordinates = model.num_generalized_coordinates
num_dofs = model.num_generalized_velocities
```

A free root contributes seven coordinates (an xyzw quaternion and a
translation) and six velocities
(angular then linear). A planar root contributes heading, x and y.
In the example above, apply a 0.1 radian increment to the hinge in
both worlds. The third velocity column belongs to the hinge.

```python
import numpy as np

increment = np.zeros((1, num_dofs), dtype=np.float32)
increment[0, 2] = 0.1
delta = runtime.import_arrays(increment)
q_dot = runtime.configuration_derivative(state.q, state.v)
next_q = runtime.retract_configuration(state.q, displacement=delta)
displacement = runtime.configuration_difference(q_from=state.q, q_to=next_q)
```

The derivative and updated configuration have shape `(W, nq)`. The
displacement has shape `(W, nv)` and follows velocity order. Each input
can have one shared row or one row per world. For a free root, the
difference uses the shortest rotation. A zero quaternion or an ambiguous
rotation at π raises `ValueError` in eager execution. Under JAX tracing
or CUDA graph capture the affected rotation contains NaNs.

## Dynamics

Dynamics follow the same tree as poses and Jacobians. Joint armature,
spring and damping loads use velocity order. Each rod contributes distributed
inertia at its quadrature nodes. A rigid rod keeps this inertia with zero
strain coordinates. You can attach extra inertia at a material point or on
either side of a joint. The center of mass and central inertia follow the
chosen frame, including mount offsets.

Use circular, rectangular or elliptical cross sections, including concentric
cavities. A `CrossSectionProfile` varies dimensions and orientation along the
rod. A `MaterialProfile` interpolates Young's modulus and either Poisson's
ratio or the shear modulus. Use the same pair at every knot. Both profiles
use fractions of the reference length. The integration grid splits at their knots.

By default rods use effective shear areas and Saint-Venant torsion. For
measured values pass, for example,
`constitutive_law=smx.RodConstitutiveLaw(shear_correction=(0.8, 0.7), torsion_constant=2e-8)`
to `LinkSpec`. The shear factors follow the rotated y and z axes. The
torsion constant is in m⁴. For solid sections you can also select
`transverse_shear="uniform"` or `torsion="polar_moment"` independently.

Update outer dimensions and elastic constants in `params`. Cavity dimensions
are fixed at build time. Rectangular tubes need equal wall thickness for
Marshall torsion. Hollow ellipses use a table for aspect ratios up to 5 and
inner to outer axis ratios from 0.01 to 0.99. Rebuild when those axes change,
or supply both corrections explicitly to use other dimensions.

Set `viscosity` in Pa·s on `IsotropicMaterial` for rate dependent stress.
It defaults to zero. If you have measured sectional matrices, supply
`material=smx.SectionalLinearMaterial(stiffness=K, damping=D)` on the link.
Both matrices are symmetric positive semidefinite and use the order
`(kappa_x, kappa_y, kappa_z, sigma_x, sigma_y, sigma_z)`. Their axes are
already those of the material frame. The cross section still determines
mass and inertia. A profile interpolates each matrix entry between knots.

The passive force includes elastic and viscous contributions. Only the
elastic contribution stores energy. Use `runtime.stiffness_matrix` and
`runtime.damping_matrix` to inspect the projected operators.

Use the same two worlds and nine coordinates as in [Kinematics of chains and trees](#kinematics-of-chains-and-trees).

```python
params = runtime.parameters()
state = runtime.state(params)
terms = runtime.dynamics_terms(params, state)
assert terms.inertia_matrix.shape == (2, num_dofs, num_dofs)
desired = runtime.import_arrays(np.zeros((1, num_dofs), dtype=np.float32))
effort = runtime.inverse_dynamics(params, state, acceleration=desired)
acceleration, status = runtime.forward_dynamics(
    params, state, external_force=effort, errors="return"
)
status.raise_if_failed()
```

### Choosing a forward dynamics solver

Both backends accept `forward_dynamics_solver` when preparing a model or
calling `ModelRuntime.from_models`. The choice applies to all worlds and
integration stages. Both methods solve the same equations and report
`SINGULAR` if an inertia pivot fails, including at zero effort.

| Choice | How it works |
|---|---|
| `"dense"` (default) | Assemble the generalized inertia matrix and factor it by Cholesky. This often works well for small models. |
| `"recursive"` | Eliminate local joint and strain coordinates toward the base, then recover accelerations outward. This saves matrix storage on long chains with narrow local bases. |

All quadrature points in a cell share its strain coordinates. Each contributes
inertia at its own location. A mount specified in meters can move between
cells as the rod length changes. The solver groups cells when needed to
preserve the coupling at that mount.

A force on the left finger in the [hinged rod example](modeling/selections.md#follow-a-branch)
can accelerate the right finger through their shared support. Both solvers
account for the mass of the distal link beyond the fork. The recursive
solver combines the reactions of both fingers at their attachment frame.

=== "JAX"

    ```python
    recursive = model.prepare(
        backend="jax", num_worlds=2, forward_dynamics_solver="recursive"
    )
    ```

=== "Warp"

    ```python
    recursive = model.prepare(
        backend="warp", num_worlds=2, forward_dynamics_solver="recursive"
    )
    ```

```python
fields = recursive.parameters()
initial = recursive.state(fields)
a = recursive.forward_dynamics(fields, initial)
effort = recursive.inverse_dynamics(fields, initial, acceleration=a)
inertial_effort = recursive.inertia_product(fields, initial, acceleration=a)
```

Both forward solvers use the same recursive effort queries.
`inertia_product` computes `M @ a`. `inverse_dynamics` also includes Coriolis,
gravity and passive forces. Neither query requires a forward solve.

In mixed mode, JAX and Warp reuse the forward
solver's factors for state, parameter, command and external force products.
Each integration stage retains its own factors. The recursive method
differentiates local motions and loads without forming a global inertia
matrix. See [integration](integration.md) for the derivative policies.

```python
query = recursive.query("forward_dynamics", wrt=("state", "external_force"))
a, record = query.linearize(fields, initial, external_force=effort)
with record:
    delta = record.jvp(external_force=effort)
    gradient = record.vjp(a)  # gradient of half the squared acceleration norm
```

On CUDA the dense solver splits eligible deformable models into separate
passes for motion, projection, assembly and solution. The choice depends on
model structure. For a smaller workspace, request a fused kernel explicitly
on a dense Warp runtime. Allocate the workspace before graph capture.

```python
from soromox.execution.warp import api

dense = model.prepare(backend="warp", device="cuda:0", num_worlds=2)
fields = dense.parameters()
work = api.allocate_workspace(dense, "forward_dynamics", fused=True)
a = dense.forward_dynamics(fields, dense.state(fields), workspace=work)
```

### Force convention

For an unconstrained model the required generalized effort is
`tau = M @ a + Cv + G + P` in each world. Use `runtime.dynamics_terms(params, state)`
to assemble all four quantities together. Each field is also available as an
individual query, for example `runtime.gravity_force(params, state)`.

| Field and query | Meaning | Shape |
|---|---|---|
| `inertia_matrix` | Generalized inertia M | `(W, nv, nv)` |
| `coriolis_force` | Coriolis and centrifugal effort Cv | `(W, nv)` |
| `gravity_force` | Effort G needed to balance gravity | `(W, nv)` |
| `passive_force` | Effort P needed to balance rod elasticity, joint springs and damping | `(W, nv)` |

All forces use the ordering of `state.v`. The signs follow the inverse
dynamics equation. For example, when the mechanism is stationary,
`inverse_dynamics` at zero acceleration gives `G + P`. To hold the initial
pose of a stationary model with two worlds, supply one shared acceleration.
For low inertia coordinates, use double precision to reduce the effect of
rounding the holding load before the forward solve.

=== "JAX"

    ```python
    import jax.numpy as jnp

    zero = jnp.zeros_like(state.v[:1])
    hold = runtime.inverse_dynamics(params, state, acceleration=zero)
    acceleration = runtime.forward_dynamics(params, state, external_force=hold)
    ```

=== "Warp"

    ```python
    import warp as wp

    zero = wp.zeros((1, state.v.shape[1]), dtype=state.v.dtype, device=runtime.device)
    hold = runtime.inverse_dynamics(params, state, acceleration=zero)
    acceleration = runtime.forward_dynamics(params, state, external_force=hold)
    ```

`forward_dynamics` returns generalized accelerations. Pass actuator commands as
`control` and additional generalized effort as `external_force=`. This effort
defaults to zero and pairs with `state.v` in the power product. The equation
above uses `tau` for total applied effort. Loads and prescribed accelerations accept native
arrays of shape `(1, nv)` or `(W, nv)`.

For JAX transformations use `errors="return"` and keep diagnostics in the
auxiliary result. `DynamicsTerms` is a pytree with four array leaves.
A numerical failure marks all fields of the failed world with NaNs.
A singular inertia matrix can still be inspected and multiplied. Solving
for acceleration requires a nonsingular matrix.

### Static balance

`runtime.static_residual(params, state)` returns the effort required to hold
the current configuration. It adds gravitational and elastic compensation
at zero velocity. Subtract the applied generalized load to test equilibrium.
A free equilibrium has zero residual. Request derivatives through
`runtime.query("static_residual", wrt=("state",))` on either backend.

### System matrices and energies

Use the system matrices for vibration analysis, parameter identification
and feedback control. Evaluate them at the same state and parameters.
The four fields of `dynamics_terms` are the inertia matrix, Coriolis force,
gravity force and passive force. Request additional terms individually.

```python
M = runtime.inertia_matrix(params, state)
K = runtime.stiffness_matrix(params, state)
D = runtime.damping_matrix(params, state)
C = runtime.coriolis_matrix(params, state)
energy = runtime.total_energy(params, state)
```

`K` differentiates the elastic force along tangent displacements.
`D` differentiates the damping force with respect to velocity.
`C` is half the velocity derivative of the quadratic Coriolis force, so
`C @ v` gives the Coriolis force in one world. Use
`elastic_force` and `damping_force` separately to account for spring preload.
Their sum gives `passive_force`. The potential energy is the sum of
`gravitational_energy` and `elastic_energy`. Add `kinetic_energy` for the
total. Each energy has shape `(W,)`. Warp evaluates these quantities directly.
For derivatives, Warp records the expressions and works best with small models.

In Warp, pass `workspace`, `out` and `status` to reuse buffers. For mixed
worlds, results are keyed by model and diagnostics keep global world order.
JAX accepts `errors="return"` for use inside a transformation and rejects
caller buffers.

## Actuator forces and rates

Use `DirectEffort` with a signed `FixedRatioTransmission`, tendon, pushrod or
constant area chamber. A chord joins two frame origins. Prescribed spans
follow a linear, piecewise linear, helical or custom profile on a rod. A
chamber uses volume as its coordinate and pressure as its effort. A positive
tendon tension pulls in the direction of shortening. Its transmission
coordinate is the negative length.

To compute the generalized force, call `runtime.actuation_force` directly.
It accumulates the actuator contributions without assembling the matrix.

```python
control = runtime.control()
force = runtime.actuation_force(params, state, control)
```

Each query can run independently. `actuator_efforts` returns one output per
effort channel. `actuation_force` returns one force per degree of freedom.
In each world, the actuation matrix `B` maps efforts to forces as
`B @ efforts` and generalized velocities to transmission rates as `B.T @ v`.

```python
matrix = runtime.actuation_matrix(params, state)
coordinates = runtime.transmission_coordinates(params, state)
velocities = runtime.transmission_rates(params, state)
efforts = runtime.actuator_efforts(params, state, control)
rates = runtime.state_derivative(params, state, control)
```

The hinge example has no actuators, so the matrix has zero columns.
Pass commands through `runtime.control()` on an actuated model. Command limits
apply before filtering and effort limits apply before projection. A first
order filter uses its current value for the effort and returns
`(command - value) / time_constant` in `rates.actuator_state_dot`.
The other fields are `rates.q_dot` and `rates.v_dot`. A query leaves
the input state intact. Pass `external_force` to add a separate load once.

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
runtime = ModelRuntime.from_models(
    [chain, rod, chain], backend="warp", device="cpu", dtype="float64"
)
params = runtime.parameters()
state = runtime.state(params)
desired = {
    chain: wp.zeros((2, 2), dtype=wp.float64, device="cpu"),
    rod: wp.zeros((1, 6), dtype=wp.float64, device="cpu"),
}
effort = runtime.inverse_dynamics(params, state, acceleration=desired)
acceleration = runtime.forward_dynamics(params, state, external_force=effort)
terms = runtime.dynamics_terms(params, state)
assert terms[chain].inertia_matrix.shape == (2, 2, 2)
```

## Interpreting constraint reactions

For a constrained model, use `runtime.forward_dynamics(params, state, control)`
for acceleration alone. If you also need reactions, a single call to
`result = runtime.constraint_dynamics(params, state, control)` returns both
`result.acceleration` and `result.reactions`. For heterogeneous Warp worlds,
`constraint_equations` and `constraint_dynamics` return a mapping keyed by
model. Select `result[model]` to inspect that model's reactions.

A positive `result.num_dependent_rows` means some equations repeat restrictions
already imposed by other rows.
Only the net reaction `result.generalized_force` is determined by the exact equations.
Individual forces in `result.reactions` can depend on how the solver handles redundant
rows. Regularization selects a distribution by introducing compliance. The reported
rank and dependent row count describe the physical system before regularization.

Warp solves one load per constraint row. By default it processes one load at a
time on CPU and all loads in parallel on CUDA. To reduce temporary storage on
CUDA, pass `max_concurrent_loads` to `model.prepare`. For example,
`max_concurrent_loads=2` solves up to two loads at a time per world. A value
of one reuses the recursive solver's existing workspace.
