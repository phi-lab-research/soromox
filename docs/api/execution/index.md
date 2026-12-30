# Execution Backends

The `soromox.execution` package defines the backend names and optional
tuning parameters used by supported system classes. The user-facing workflow is
described in
[Execution Devices and Backends](../../user-guide/execution-devices-and-backends.md).

!!! note "Use the system methods in normal applications"
    Most users should not call classes or functions in this package directly.
    Construct `GVS`, `PCS`, or `PlanarPCS` with `backend="auto"`, `"jax"`, or
    `"warp"`, then call the public kinematics and dynamics methods. The
    lower-level interfaces below primarily support typed configuration and
    external integration packages.

## Public configuration

`ExecutionBackend` is the accepted backend-name type. `GVSBackendParams` and
`PCSBackendParams` group family-specific launch tuning rather than adding
backend-specific keywords to each system constructor.

```python
from soromox.execution import PCSBackendParams
from soromox.systems import PCS

robot = PCS.from_links(
    links,
    backend="auto",
    backend_params=PCSBackendParams(warp_block_dim=256),
)
```

::: soromox.execution
    options:
      show_root_heading: true
      show_source: false
      heading_level: 2
      members:
        - ExecutionBackend
        - GVSBackendParams
        - PCSBackendParams
        - DEFAULT_GVS_BLOCK_DIM
        - DEFAULT_GVS_LARGE_BLOCK_DIM
        - DEFAULT_PLANAR_PCS_BLOCK_DIM
        - DEFAULT_PCS_BLOCK_DIM

## Model runtime and mechanical queries

See [Model runtime](../../user-guide/execution/runtime.md) for device
selection and world dimensions. See
[Kinematics and Dynamics](../../user-guide/kinematics-and-dynamics.md)
for pose and Jacobian conventions, force signs and worked examples.

Frame queries evaluate poses, Jacobians, Jacobian rates and strain.
Choose the [forward dynamics solver](../../user-guide/kinematics-and-dynamics.md#choosing-a-forward-dynamics-solver)
when preparing the runtime. Both methods share the same query and status.
Use `inertia_product` for inertial effort and `inverse_dynamics` for total required effort.
Both queries use recursive evaluation with either forward solver.

Individual matrices, forces and energies precede `dynamics_terms`, followed by
`static_residual`,
`inverse_dynamics` and `forward_dynamics`. In array shapes, `nq` denotes
`model.num_generalized_coordinates` and `nv` denotes
`model.num_generalized_velocities`.

::: soromox.execution.runtime.ModelRuntime
    options:
      show_root_heading: true
      show_source: false
      heading_level: 3

::: soromox.execution.mechanics.DynamicsTerms
    options:
      show_root_heading: true
      show_source: false
      heading_level: 3

## Derivatives near a constraint switch

Use these methods on the differentiable query returned by
`solver.query("step", wrt=("state",))`. See
[Time integration](../../user-guide/integration.md#sensitivities-near-a-constraint-switch)
for when to use each method.

::: soromox.execution.derivatives.DifferentiableQuery
    options:
      show_root_heading: false
      show_root_toc_entry: false
      show_source: false
      heading_level: 3
      members:
        - linearize_at_offset
        - smoothed_directional_derivative

## Child modules

- [`soromox.execution.config`](configuration.md) defines stable typed
  configuration.
- [`soromox.execution.warp`](warp/index.md) describes the optional Warp-native
  integration surface.
- [`soromox.execution.warp.gvs`](warp/gvs.md) exposes reusable GVS
  operands, kernels, and launch functions.
- [`soromox.execution.warp.pcs`](warp/pcs.md) exposes reusable PCS
  operands, kernels, and launch functions.

Backend dispatch, transformation rules, lazy loading, and family executors are
private implementation modules. Their names and call contracts may change
without notice and are intentionally excluded from the public API reference.
