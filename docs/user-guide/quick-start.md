# Simulate a bending rod

Apply a 1 N tendon command to a 20 cm rod. Two worlds share the same
command and differ in density. Compare their curvature after 10 ms.

## Install one backend

From the project root, select one tab and follow that backend throughout.

=== "JAX"

    ```bash
    python -m pip install -e ".[jax]"
    ```

=== "Warp"

    ```bash
    python -m pip install -e ".[warp]"
    ```

## Define the rod

The base is fixed and gravity is zero. One constant bending mode about
local z gives a single curvature coordinate in radians per meter.

```python
import soromox as smx
import soromox.model as sm

rod = sm.LinkSpec(
    "rod", length=0.20, density=1050.0,
    material=sm.IsotropicMaterial(2e6, 0.45),
    cross_section=sm.CrossSection.rectangular(height=0.012, width=0.008),
)
offset = (0.003, 0.0)
span = sm.Span(
    rod.frame(fraction=0, offset_yz=offset),
    rod.frame(fraction=1, offset_yz=offset),
    routing=sm.routing.PrescribedPath.linear(intercept_yz=offset),
)
motor = sm.ActuatorSpec(
    "motor", transmission=sm.Tendon(span), model=sm.DirectEffort(),
    command_filter=sm.FirstOrderFilter(time_constant=0.02),
)
spec = sm.ModelSpec(rod, actuators=[motor], gravity=(0.0, 0.0, 0.0))
model = spec.build(spatial_discretization=sm.GVS.legendre(
    order=0, strain_components=("kappa_z",),
))
```

## Prepare two worlds

Use double precision on CPU. The leading dimension of one in the command
shares it across both worlds. The density has one value per world.

=== "JAX"

    ```python
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    run = model.prepare(backend="jax", device="cpu", dtype="float64", num_worlds=2)
    density = jax.device_put(jnp.array([1050.0, 1100.0]), run.device)
    command = jax.device_put(jnp.array([[1.0]]), run.device)
    ```

=== "Warp"

    ```python
    import warp as wp

    run = model.prepare(backend="warp", device="cpu", dtype="float64", num_worlds=2)
    density = wp.array([1050.0, 1100.0], dtype=wp.float64, device=run.device)
    command = wp.array([[1.0]], dtype=wp.float64, device=run.device)
    ```

## Integrate from rest

```python
params = run.parameters().at[rod].set(density=density)
state = run.state(params)
control = run.control(motor=command)
solver = run.integrator(smx.RK4(), dt=0.0001)
history = solver.rollout(params, state, control, duration=0.01, save_dt=0.001)
assert history.state.q.shape == (2, 11, 1)
print(history.continuation.state.q)
```

The last curvatures are approximately 0.002739 and 0.002615 rad/m. The
denser rod accelerates more slowly. The filter reaches about 0.39347 N
in both worlds. Each trajectory has eleven samples including the initial
state. See [Time integration](integration.md) to change methods, resume
a rollout or differentiate one step.

## Inspect the final cross sections

Use the same call on either backend. Sample the four corners of the
rectangular rod at its base, midpoint and tip in both worlds.

```python
grid = rod.frame(fraction=((0.0, 0.5, 1.0),))
vertices = run.cross_section_contours(params, history.continuation.state, grid, points=4)
assert vertices.shape == (2, 3, 4, 3)
```

Run `examples/runtime/run_jax.py` or `examples/runtime/run_warp.py` for
this example and a mechanism with two revolute joints.
