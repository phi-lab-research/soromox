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

| Query | Model | CPU | GPU |
|---|---|---|---|
| Forward-dynamics full state Jacobian | Large, full-strain PCS | Custom | Autodiff |
| Forward-dynamics state JVP or VJP | Large, full-strain PCS | Custom | Autodiff |
| Control, mixed-input, parameter, or rollout gradients | All models | Autodiff | Autodiff |
| All other dynamics derivatives | All models | Autodiff | Autodiff |

### Energy

Use **autodiff for all energy gradients**, including configuration, velocity,
parameter, and directional derivatives.

## Selecting the mode

Autodiff is the package default on CPU and GPU. For a recommended custom workload,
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

The switch applies to ordinary JAX transformations of system methods. Explicit
analytical helpers such as `forward_dynamics_state_jacobian`, numerical-safety
primitives, and implicit solvers retain their specified derivative algorithms.
Execution backend selection is independent; see
[Execution Devices and Backends](execution-devices-and-backends.md#differentiation).

## Explicit PCS dynamics Jacobians

For an algorithm that needs complete matrices, PCS provides explicit assembly:

```python
A = robot.forward_dynamics_state_jacobian(t, y, (u,))
A, B, E = robot.forward_dynamics_jacobians(t, y, (u, tau_ext))
```

`A`, `B`, and `E` differentiate the packed state derivative with respect to
state, actuator controls, and external generalized force. These methods are
independent of `custom_jvp_mode`. Standard fixed-base PCS uses the analytical
inertial recurrence and differentiates actuator and passive forces locally.
Custom effort, routing, friction, or passive laws therefore retain analytical
inertia assembly. Floating bases, custom inertia, subclasses, and auxiliary
state layouts use autodiff of the complete dynamics.

Calling `jax.jacfwd(robot.forward_dynamics, argnums=1)` or `jax.jacrev(...)`
does not select this explicit assembly. With custom mode disabled, JAX
differentiates the primal equations. With custom mode enabled, JAX builds the
matrix from the registered directional rule: PCS uses an analytical inertial
action for supported state directions on CPU and AD term actions on GPU.
Model-parameter directions, including mixed state/parameter directions, use AD
term actions. Unsupported inertia uses general AD.

Use the explicit methods when the application needs these matrices. JVPs,
VJPs, and scalar-loss gradients can use directional rules without allocating
full matrices. The best-performing route depends on the model and device.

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
| PCS | Hybrid | Hybrid | Analytical | Analytical |
| ISupport | AD | AD | AD | AD |
| GVS, Helicoidal | AD | AD | AD | AD |

PCS rules require standard fixed-base inertia. Custom actuator/passive laws use
local AD; floating bases and custom inertia use general AD. Velocity-only term
directions and parameter derivatives, including mixed state/parameter requests,
use AD.

Custom mode can improve state-derivative performance for larger PCS models on
CPU. Prefer autodiff on GPU. Measure your application's derivative queries
before changing the default; enabling custom mode does not guarantee a speedup.

For ill-conditioned models, check derivative accuracy with convergence tests or
higher-precision references. Agreement between custom mode and AD alone is not
an accuracy guarantee.

### Energy

| Model | Gravitational: `q` | Elastic: `q` | Kinetic: `(q, v)` | Potential / total |
|---|---|---|---|---|
| Pendulum | Analytical | Analytical | Hybrid | Analytical / Hybrid |
| ArticulatedSoftRobot, McKibbenActuatedUMArm | Analytical | Analytical | Hybrid | Analytical / Hybrid |
| PlanarPCS, PlanarHSA | Analytical | Analytical | Hybrid | Analytical / Hybrid |
| PCS, ISupport | AD | Analytical | Hybrid | Hybrid |
| GVS, Helicoidal | Analytical | Analytical | Hybrid | Analytical / Hybrid |

Kinetic rules use inertia and convective-force actions. Potential/total energies
compose their contributions. Parameter and floating-base requests use joint AD.

## Examples

The snippets assume valid `q`, velocity `v`, state `y = robot.pack_state(q, v)`,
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
terms, dterms = jax.jvp(robot.dynamics_terms, (q, v), (dq, dv))
Dq, Dv, Da = jax.jacfwd(robot.inverse_dynamics, argnums=(0, 1, 2))(q, v, a)

# Energy: gradients of a scalar objective.
dE_dq, dE_dv = jax.grad(robot.total_energy, argnums=(0, 1))(q, v)
```

`inverse_dynamics(q, v, a)` returns `M @ a + Cqd + G + passive_force(q, v)`.
Subtract external effort before allocating actuator controls.

For discrete-time matrices or rollout losses, differentiate the integration step
or complete rollout. For example, a fixed-base Euler step is
`step = lambda y, u: y + dt * field(y, u)`. Floating-base poses need an integrator
that preserves their representation. For parameter gradients, construct candidates
through immutable [parameter updates](parameters-and-optimization.md#differentiating-parameter-updates)
inside the differentiated function.

Run `python examples/differentiation/derivative_modes.py` for all three families
of queries; add `--custom-derivatives` to enable the optional rules.
