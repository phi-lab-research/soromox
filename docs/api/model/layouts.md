# Resolved layouts

The following counts give the number of scalar entries per world.
The last three are also available on each `ActuatorSpec`. The model
sums them independently across its drives.

| Property | Entries |
|---|---|
| `num_generalized_coordinates` | Configuration vector `q`, including four quaternion entries for a spatial free base |
| `num_generalized_velocities` | Velocity vector `v`, including three angular velocities for a spatial free base |
| `num_control_inputs` | Command vector `u` |
| `num_actuator_states` | Actuator memory, counting shared state once per drive |
| `num_efforts` | Scalar outputs before transmission to the mechanism |

::: soromox.model.Model

::: soromox.model.LinkLayout

::: soromox.model.JointLayout

::: soromox.model.QuadratureLayout
