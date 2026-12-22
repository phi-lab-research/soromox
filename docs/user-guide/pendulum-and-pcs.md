# Pendulum and PCS examples

These system examples use JAX and the rendering extra. See the
[installation instructions](../installation.md) for viewer prerequisites.
To compare JAX and Warp on the same rod, run the [Quick Start](quick-start.md).

## Simulate a double pendulum

Simulate a double pendulum with the JAX pendulum class.

!!! tip "Tabbed Interface"
    This example is broken down into four tabs. Click through each tab to see the complete workflow: **Setup** → **Initialize** → **Simulate** → **Analyze**. All code blocks build on previous tabs.

=== "🔧 Setup"

    ```python
    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    from soromox.systems import Pendulum, PendulumParams, SystemState
    from soromox.rendering import RendererConfig, GeometryConfig
    from soromox.rendering.viser_renderer import ViserRenderer

    # Define parameters for a double pendulum
    num_links = 2
    params = PendulumParams(
        length=jnp.array([0.5, 0.3]),
        center_of_mass_length=jnp.array([0.25, 0.15]),
        mass=jnp.array([1.0, 0.5]),
        moment_inertia=jnp.array([0.1, 0.05]),
        gravity=jnp.array([0.0, -9.81]),
        joint_stiffness=jnp.zeros((num_links, num_links)),
        joint_damping=jnp.zeros((num_links, num_links)),
        joint_rest_configuration=jnp.zeros((num_links,)),
        radius=jnp.array([0.025, 0.015]),
    )
    ```

=== "🏗️ Initialize"

    ```python
    # Create the system using the class API
    robot = Pendulum(params=params)

    # Set initial conditions
    q0 = jnp.array([jnp.pi/4, jnp.pi/6])   # Initial angles [rad]
    v0 = jnp.array([0.0, 0.0])            # Initial velocities [rad/s]
    initial_state = SystemState(t=0.0, y=robot.pack_state(q0, v0))
    ```

=== "⚡ Simulate"

    ```python
    # Configure simulation
    t_span = (0.0, 5.0)  # 5 seconds
    solver_dt = 0.01    # 10ms timestep

    # Zero control torques
    u = jnp.zeros((num_links,))

    # Integrate using the class helper (Diffrax under the hood)
    trajectory = robot.rollout_to(
        initial_state=initial_state,
        u=u,
        t1=t_span[1],
        solver_dt=solver_dt,
        save_dt=solver_dt,
    )
    ts = trajectory.t
    q_ts, v_ts, _ = robot.split_state(trajectory.y)
    ```

=== "📊 Analyze"

    ```python
    # Extract results from trajectory

    # Compute end-effector (last tip) trajectory over time (using vmap for batched time sample processing)
    # forward_kinematics_tips returns [theta, px, py] for each link tip
    xee_ts = jax.vmap(robot.forward_kinematics_tips)(q_ts)[:,-1,1:]
    ```

    ```python
    # Create visualization with three subplots
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))

    # Plot 1: Joint angles over time
    ax1.plot(ts, q_ts[:, 0], label='Joint 1', linewidth=2, color='#1f77b4')
    ax1.plot(ts, q_ts[:, 1], label='Joint 2', linewidth=2, color='#ff7f0e')
    ax1.set_ylabel('Joint Angles [rad]')
    ax1.set_title('🔄 Joint Angles vs Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Joint velocities over time
    ax2.plot(ts, v_ts[:, 0], label='Joint 1', linewidth=2, color='#1f77b4')
    ax2.plot(ts, v_ts[:, 1], label='Joint 2', linewidth=2, color='#ff7f0e')
    ax2.set_ylabel('Joint Velocities [rad/s]')
    ax2.set_title('💨 Joint Velocities vs Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: End-effector trajectory in workspace
    ax3.plot(xee_ts[:, 0], xee_ts[:, 1],  # x and y coordinates of the end-effector
             linewidth=3, color='#2ca02c', alpha=0.8)
    ax3.scatter(xee_ts[0, 0], xee_ts[0, 1],
                s=100, color='green', marker='o', label='Start', zorder=5)
    ax3.scatter(xee_ts[-1, 0], xee_ts[-1, 1],
                s=100, color='red', marker='s', label='End', zorder=5)
    ax3.set_xlabel('X Position [m]')
    ax3.set_ylabel('Y Position [m]')
    ax3.set_title('🎯 End-Effector Trajectory')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.axis('equal')

    plt.tight_layout()
    plt.show()
    ```

    ```python
    # Interactive 3D visualization with ViserRenderer
    # Opens a web-based interface in your browser for interactive exploration
    viser_renderer = ViserRenderer(robot, config=RendererConfig(geometry=GeometryConfig(num_points=50, backbone_style="discrete")))
    viser_renderer.render_sequence(
        ts,
        q_ts,
        playback_speed=1.0,
        loop=True,
        autoplay=True,
        plot_configurations=True,
        robot_name="Pendulum",
    )
    # The visualization will open in your browser automatically
    # You can interact with the 3D scene, play/pause animation, and view plots
    ```

The two angles evolve together through the pendulum dynamics. Compare
the angle and velocity plots with the path of the last tip.

## Working with system classes

### 🏗️ Object-Oriented Architecture

SoRoMoX uses an object-oriented design based on Equinox dataclasses. Systems are instantiated directly as classes:

```python title="System Creation"
from soromox.systems import (
    ArticulatedSoftRobot,
    ArticulatedSoftRobotParams,
    LinkSpec,
    PCS,
)
# For spatial articulated soft robots
robot = ArticulatedSoftRobot(params=ArticulatedSoftRobotParams(...))

# For soft continuum robots (PCS and GVS)
robot = PCS.from_links([LinkSpec.circular(...)], backend="auto")
```

`backend="auto"` is already the default, so it can normally be omitted. It
keeps supported operations on JAX/XLA on CPU and selects Warp for supported GPU
kinematics and dynamics. The choice follows normal calls to
`forward_kinematics()`, `dynamics_terms()`, `forward_dynamics()`, and the
corresponding batched methods. A direct query can be compared with
`robot.dynamics_terms(q, v, backend="jax")` without rebuilding the model. See
[Execution Devices and Backends](execution-devices-and-backends.md) for the
supported systems, automatic-selection rules, differentiation behavior, and
performance settings.

**Key Benefits:**

- **Extensibility**: Easy to subclass and modify methods (e.g., custom actuation mappings)
- **JAX Compatibility**: Full support for JIT compilation, automatic differentiation, and vectorization
- **Type Safety**: Clear interfaces with static type checking
- **Performance**: Optimized computation graphs compiled at runtime

### 📋 Typed Parameters

Each robot system expects a typed Equinox PyTree params object. Numeric fields are
JAX arrays, so same-shape updates can flow through `jit`, `grad`, and `vmap`
without changing the compiled structure.

When omitted, the robot constructor's `base_pose` mounts a fixed robot upright
(+y planar, +z spatial), and `gravity` uses Earth gravity in the negative
vertical world direction. Gravity is an inertial-frame vector and is not
rotated with the base. Use `poses.planar_mounting_pose(...)` or
`poses.spatial_mounting_pose(...)` for named horizontal, upright, and hanging
mountings. Explicit arrays remain available for custom poses, gravity
directions, and zero-gravity models. See
[Parameters](../api/utilities/parameters.md#world-frame-mounting-and-gravity-defaults)
for exact vectors and quaternions.

```python title="Parameter Structure"
links = [
    LinkSpec.circular(
        length=length,
        radius=radius,
        density=density,
        reference_strain=reference,
        young_modulus=young,
        shear_modulus=shear,
        material_damping_coefficient=material_damping,
    )
    for length, radius, density in zip(link_lengths, radii, densities)
]
robot = PCS.from_links(links)
robot = robot.update_link_params(length=new_lengths)
```

For routed tendons, pushing rods, muscles, and equivalent pressure chambers,
continue with the dedicated [Threadlike actuation guide](../api/actuation/threadlike.md).

!!! note "Units Matter"
    Always use consistent SI units (meters, kilograms, seconds) for reliable results.

### 🔄 State Representation

A `SystemState` holds time, the packed robot state, and optional input,
controller, and environment data. The configuration `q` has `robot.num_coordinates`
entries. Generalized velocity `v` and acceleration `a` each have
`robot.num_velocities` entries.

```python title="SystemState"
from soromox.systems import SystemState

state = SystemState(t=0.0, y=robot.pack_state(q, v))
q, v, auxiliary = robot.split_state(state.y)
qdot = robot.configuration_derivative(q, v)
```

For fixed and planar bases, `qdot` equals `v`. A [spatial floating base](floating-base-systems.md)
stores four quaternion components for orientation and three angular velocity
components. Use `qdot` as the direction for time derivatives of functions of
`q`, and `v` for dynamics and velocity Jacobians.

---

## 🤖 Soft Robot Example

Sample a planar rod at 100 positions. Run the shared setup, choose a backend and then evaluate the backbone.

```python
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from soromox.systems import LinkSpec, PlanarPCS

jax.config.update("jax_enable_x64", True)

# Create a 3-segment soft robot
num_segments = 3
links = [
    LinkSpec.circular(
        length=0.1,
        radius=0.02,
        density=1070.0,
        reference_strain=[0.0, 1.0, 0.0],
        young_modulus=2e3,
        shear_modulus=1e3,
        material_damping_coefficient=318.0,
    )
    for _ in range(num_segments)
]
# Note: Damping helps stabilize simulations and represents material dissipation.

```

=== "JAX"

    ```python
    robot = PlanarPCS.from_links(links, backend="jax")
    ```

=== "Warp"

    ```python
    robot = PlanarPCS.from_links(links, backend="warp")
    ```

```python
# Define configuration (strains)
# Each segment has 3 strain components: [curvature, shear_x, shear_y]
q = jnp.array([0.1, 0.0, 0.0,  # Segment 1: [curvature, shear_x, shear_y]
               0.2, 0.0, 0.0,  # Segment 2
               0.3, 0.0, 0.0]) # Segment 3

# Compute forward kinematics along the robot
s_values = jnp.linspace(0, robot.L.sum(), 100)
backbone_shape = robot.forward_kinematics_abscissa_batched(q, s_values)

# Extract positions for plotting
# The batched method returns [theta, px, py] at each abscissa.
x_positions = backbone_shape[:, 1]  # X coordinates
y_positions = backbone_shape[:, 2]  # Y coordinates

# Visualize the robot shape
plt.figure(figsize=(10, 6))
plt.plot(x_positions, y_positions, 'b-', linewidth=4, label='Robot Backbone')
plt.scatter(x_positions[0], y_positions[0], s=150, color='green',
            marker='o', label='Base', zorder=5)
plt.scatter(x_positions[-1], y_positions[-1], s=150, color='red',
            marker='s', label='Tip', zorder=5)
plt.xlabel('X Position [m]')
plt.ylabel('Y Position [m]')
plt.title('🌊 Soft Continuum Robot Shape')
plt.legend()
plt.grid(True, alpha=0.3)
plt.axis('equal')
plt.show()
```

### Tip Jacobian

```python
# Compute Jacobian at the end-effector
s_tip = robot.L.sum()  # End of the robot
J = robot.jacobian_inertialframe(q, s_tip)

print(f"🔍 Jacobian shape: {J.shape}")
print(f"📏 Jacobian matrix:\n{J}")

# Analyze manipulability
manipulability = jnp.sqrt(jnp.linalg.det(J @ J.T))
print(f"💪 Manipulability index: {manipulability:.4f}")

```

The Jacobian maps generalized velocities to tip velocity. See
[Differentiation](differentiation.md) for gradients through a rollout.
