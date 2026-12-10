# Differentiation

Use JAX transformations on system methods for derivatives of kinematics,
dynamics, energies, and simulated trajectories. State, control, and continuous
model parameters are differentiable.

## Choosing a representation

| Task | JAX operation | Result |
|---|---|---|
| Optimize a scalar loss | `grad` or `value_and_grad` | Input gradient |
| Propagate an input perturbation | `jvp` | Jacobian-vector product |
| Propagate an output sensitivity | `vjp` | Vector-Jacobian product |
| Supply matrices to a controller or solver | `jacfwd` or `jacrev` | Full Jacobian |

Use products for directional sensitivities and scalar losses. Form full matrices
when the algorithm consumes their entries, as in many MPC linearizations.

PCS and GVS also provide `forward_dynamics_state_jacobian` and
`forward_dynamics_jacobians` for explicit state and input matrices. These use
analytical inertia and component force derivatives where supported. Direct
actuation, frictionless material-frame or Euclidean routing, and linear material
or threadlike spring/damping laws have analytical force blocks; other laws use
component autodiff fallbacks when `custom_jvp_mode(True)` is enabled. With custom mode
disabled, these APIs differentiate the complete dynamics. Spatial floating bases
and custom sectional/tip inertia use the shared analytical inertial recurrence
in both models.

Standalone `inertia_matrix`, `gravitational_force`, `actuation_force`,
`elastic_force`, and `passive_force` queries use the same analytical rules when
custom mode is enabled. This also covers `potential_force` and the elastic and
damping force derivative helpers. Parameter directions retain AD fallbacks.
The shared `configuration_derivative` map also uses analytical derivatives,
including floating-base quaternion rates, in standalone queries and dynamics.
Overridden configuration-rate laws use AD.

## Choosing a derivative mode

**Use autodiff by default.** Enable custom derivatives for the combinations below.

### Kinematics

| Query | Model | CPU | GPU |
|---|---|---|---|
| Pose derivative with respect to arc length | PCS | Autodiff | Custom |
| Geometric-Jacobian VJP | PlanarPCS | Custom | Autodiff |
| Geometric-Jacobian VJP | PCS | Custom | Custom |
| All other kinematics derivatives | All models | Autodiff | Autodiff |

A geometric-Jacobian derivative differentiates the matrix `J(q, s)` itself.

### Dynamics

Enable custom mode to request supported analytical dynamics derivatives.
Full matrices and directional products have separate implementations;
use `forward_dynamics_jacobians` when an application consumes complete matrices.
Use JAX transformations for JVPs, VJPs and scalar-loss gradients. Benchmark the
chosen representation on the target device before selecting it for performance.

### Energy

Use **autodiff for all energy gradients**, including configuration, velocity,
parameter, and directional derivatives.

## Selecting the mode

Autodiff is the package default. For a recommended custom workload,
select the mode before the first compiled call:

```python
import jax

from soromox import custom_jvp_mode

with custom_jvp_mode(True):
    state_jvp = jax.jit(lambda y, dy: jax.jvp(
        lambda state: robot.forward_dynamics(t, state, (u,)), (y,), (dy,),
    )[1])
    dydot = state_jvp(y, dy)
```

The context restores the previous mode on exit. For an application-wide choice,
use `set_custom_jvp_enabled(True)`; `False` restores autodiff. Custom mode combines
analytical actions with AD fallbacks. The setting is process-wide and captured
when tracing; existing compiled functions retain their mode.

The switch applies to ordinary JAX transformations and public dynamics/force
Jacobian APIs. Numerical-safety primitives and implicit solvers retain their
specified derivative algorithms.
Execution backend selection is independent; see
[Execution Devices and Backends](execution-devices-and-backends.md#differentiation).

## Analytical support

These tables describe custom mode for fixed-base models. **Analytical** means a
dedicated derivative formula; **Hybrid** combines analytical actions and AD;
**AD** uses autodiff. All entries support differentiation.

### Kinematics

`J` is the geometric velocity Jacobian. For scalar PCS, PlanarPCS, and GVS
queries, `jacobian()` and `jacobian_inertialframe()` share derivative selection.

| Model | Pose: `q` | Pose: `s` | `J`: `q` | `J`: `s` |
|---|---|---|---|---|
| Pendulum | AD | AD | Analytical | AD |
| ArticulatedSoftRobot, McKibbenActuatedUMArm | AD | AD | Analytical | AD |
| PlanarPCS, PlanarHSA | AD | Analytical | Analytical | Analytical |
| PCS, ISupport | AD | Analytical | Analytical | Analytical |
| GVS, Helicoidal | AD | AD | Analytical | Analytical |

Mixed `q`/`s`, model-parameter, and floating-base requests use AD. Specialized
spatial batches can also use AD.

### Dynamics

| Model | Forward dynamics: state | Inverse dynamics: state | Terms `(M, Cqd, G)`: state | Inverse dynamics: acceleration |
|---|---|---|---|---|
| Pendulum | AD | AD | AD | AD |
| ArticulatedSoftRobot, McKibbenActuatedUMArm | AD | AD | AD | AD |
| PlanarPCS, PlanarHSA | AD | AD | AD | AD |
| PCS | Analytical + component fallbacks | Analytical + component fallbacks | Analytical | Analytical |
| ISupport | AD | AD | AD | AD |
| GVS | Analytical + component fallbacks | Analytical + component fallbacks | Analytical | Analytical |
| Helicoidal | AD | AD | AD | AD |

For PCS and GVS, **Analytical + component fallbacks** means analytical state
derivatives for inertia, the standard configuration-rate map, and supported
actuator/passive laws. An unsupported force law uses AD for that component.
An overridden configuration-rate map uses AD for that map. With supported laws,
the complete dynamics state derivative is analytical.

The terms `(M, Cqd, G)` contain inertia, convective effort, and gravity; they
exclude actuator and passive forces. Their state derivatives use analytical
recurrences. The inverse-dynamics acceleration derivative is the inertia matrix
`M`. These inertial rules support fixed and spatial floating bases, including
custom sectional and tip inertia. Products and explicit matrices share the
component force derivatives, including control derivatives. Model-parameter
derivatives, including mixed state/parameter requests, retain AD fallbacks.

Measure your application's queries before changing the default; analytical
rules do not guarantee a speedup.

For ill-conditioned models, check derivative accuracy with convergence tests or
higher-precision references. Agreement between custom mode and AD alone is not
an accuracy guarantee.

### Energy

| Model | Gravitational: `q` | Elastic: `q` | Kinetic: `(q, qd)` | Potential / total |
|---|---|---|---|---|
| Pendulum | Analytical | Analytical | Hybrid | Analytical / Hybrid |
| ArticulatedSoftRobot, McKibbenActuatedUMArm | Analytical | Analytical | Hybrid | Analytical / Hybrid |
| PlanarPCS, PlanarHSA | Analytical | Analytical | Hybrid | Analytical / Hybrid |
| PCS, ISupport | AD | Analytical | Hybrid | Hybrid |
| GVS, Helicoidal | Analytical | Analytical | Hybrid | Analytical / Hybrid |

Kinetic rules use inertia and convective-force actions. Potential/total energies
compose their contributions. Parameter and floating-base requests use joint AD.

## Forward-dynamics solver selection

`dynamics_solver="auto"` preserves the existing device routing. For a controlled
comparison, use `robot.with_dynamics_solver("dense")` or
`robot.with_dynamics_solver("spatial")`. The choice applies to both ordinary AD
and custom derivatives, including explicit dynamics Jacobian methods.
Model-parameter directions retain AD through the selected solver. The solver
choice and `custom_jvp_enabled` are independent static settings.

PCS spatial dynamics share the exponential and tangent-map calculations during
motion preparation. Floating-base inertia solves use body coordinates internally
and return accelerations in the usual world-frame coordinates. In custom mode,
base-quaternion directions differentiate the body-frame bias with AD and the
rotation maps analytically, reusing the inertia factors. This avoids cancellation
of large rotation-dependent terms. Other state directions retain the analytical
recurrence, and parameter directions retain their existing AD fallback. See
[forward-dynamics solvers](execution-devices-and-backends.md#choosing-a-forward-dynamics-solver)
for supported models and backend combinations.

## Examples

The snippets assume valid `q`, velocity `qd`, state `y = robot.pack_state(q, qd)`,
controls `u`, acceleration `a`, time `t`, backbone coordinate `s`, and matching
tangent directions.

```python
import jax
import jax.numpy as jnp

# Kinematics: a pose sensitivity along the backbone.
pose, pose_s = jax.jvp(lambda s: robot.forward_kinematics(q, s),
                       (s,), (jnp.ones_like(s),))

# Dynamics: continuous-time state and control matrices.
field = lambda y, u: robot.forward_dynamics(t, y, (u,))
A, B = jax.jacfwd(field, argnums=(0, 1))(y, u)
terms, dterms = jax.jvp(robot.dynamics_terms, (q, qd), (dq, dqd))
Dq, Dqd, Da = jax.jacfwd(robot.inverse_dynamics, argnums=(0, 1, 2))(q, qd, a)

# Energy: gradients of a scalar objective.
dE_dq, dE_dqd = jax.grad(robot.total_energy, argnums=(0, 1))(q, qd)
```

`inverse_dynamics(q, qd, a)` returns `M @ a + Cqd + G + passive_force(q, qd)`.
Subtract external effort before allocating actuator controls.

For discrete-time matrices or rollout losses, differentiate the integration step
or complete rollout. For example, a fixed-base Euler step is
`step = lambda y, u: y + dt * field(y, u)`. Floating-base poses need an integrator
that preserves their representation. For parameter gradients, construct candidates
through immutable [parameter updates](parameters-and-optimization.md#differentiating-parameter-updates)
inside the differentiated function.

Run `python examples/differentiation/derivative_modes.py` for all three families
of queries; add `--custom-derivatives` to enable the optional rules.
