# Simulate a bending rod

Release a 20 cm rod from an initial curvature of 1 rad/m and follow its
motion for 10 ms. Both tabs use the same rod, initial state and time grid.
The example runs on CPU without a viewer.

## Install the simulation dependencies

Run the command for your backend from the root of this checkout.

=== "JAX"

    ```bash
    python -m pip install -e ".[jax]"
    ```

=== "Warp"

    ```bash
    python -m pip install -e ".[jax,warp]"
    ```

    Warp computes the rod dynamics. The current system API uses JAX arrays
    and Diffrax for time integration, so this example needs both extras.

## Define the rod

Run the Python blocks in order in one session. The system class here is
`soromox.systems.GVS`. The [modeling guide](modeling/index.md) covers
the separate physical description API.

```python
import jax
import jax.numpy as jnp

from soromox.systems import (
    GVS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
    SystemState,
)

jax.config.update("jax_enable_x64", True)

segment = GVSSegment(
    link=LinkSpec.circular(
        length=0.2,
        radius=0.01,
        density=1000.0,
        young_modulus=1e6,
        shear_modulus=3.45e5,
        material_damping_coefficient=1000.0,
        reference_strain=[0, 0, 0, 1, 0, 0],
    ),
    joint=JointSpec.fixed(),
    strain_parameterization=FixedBasisStrainParameterization(
        family="legendre", strain_components=("kappa_z",), order=0
    ),
    num_gauss_points=5,
)
```

The fixed joint anchors the base. One constant bending mode about local z
gives a single curvature coordinate. Both backends use double precision.

## Choose the dynamics backend

=== "JAX"

    ```python
    robot = GVS.from_segments([segment], max_dof=1, backend="jax")
    ```

=== "Warp"

    ```python
    robot = GVS.from_segments([segment], max_dof=1, backend="warp")
    ```

## Simulate and inspect the result

```python
q0 = jnp.array([1.0])
v0 = jnp.zeros_like(q0)
initial = SystemState(t=0.0, y=robot.pack_state(q0, v0))
trajectory = robot.rollout_to(initial, t1=0.01, solver_dt=0.0001, save_dt=0.002)
q, v, _ = robot.split_state(trajectory.y)
print(trajectory.t)
print(q[:, 0])
```

The solver advances by 0.1 ms and saves a sample every 2 ms. Expect six
samples including both endpoints. At 10 ms the curvature is approximately
0.98854 rad/m. The first call can take longer while kernels compile.

Read [Core concepts](../getting-started/core-concepts.md) for the role of
each object, or choose a [device and backend](execution-devices-and-backends.md).
