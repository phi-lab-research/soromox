# PCS Warp Integration API

Use the [Warp evaluator](index.md) for planar or spatial PCS dynamics and
kinematics with native Warp arrays. The [recording example](index.md#differentiate-an-evaluation)
shows how to differentiate these outputs with respect to configuration and
velocity on CPU or CUDA. The Jacobian products below also provide kinematic
derivatives directly on Warp arrays.

For planar rods, recorded poses use the same angles as the JAX system methods.
A fixed base preserves complete turns. A floating base returns the principal
angle, so it may differ from the angle returned by `launch` by a multiple of
2π.

## Linear threadlike actuation

Prepare the routing data with `PCSThreadlikeOperands.from_model(model)`
and allocate the buffers specified by `PCSThreadlikeShapes`. Choose the
planar or spatial launcher for your model.

Use `launch_*_threadlike_actuation_matrix` to compute the actuation matrix
or `launch_*_threadlike_actuation_force` to apply controls directly.
Both launchers write all outputs, including zeros for inactive paths.
Use FP64 for physical quantities and INT32 for indices and routing spans.

## API reference

::: soromox.execution.warp.pcs.kinematics
    options:
      show_root_heading: false
      heading_level: 3
      members: [launch_forward_kinematics, launch_inertial_jacobians, launch_forward_kinematics_and_jacobians, launch_forward_kinematics_and_jvp, launch_inertial_jacobian_vjp]

::: soromox.execution.warp.pcs.actuation.operands
    options:
      show_root_heading: false
      heading_level: 3
      members: [PCSThreadlikeOperands, PCSThreadlikeShapes]

::: soromox.execution.warp.pcs.actuation.threadlike
    options:
      show_root_heading: false
      heading_level: 3
      members: [launch_planar_threadlike_actuation_matrix, launch_spatial_threadlike_actuation_matrix, launch_planar_threadlike_actuation_force, launch_spatial_threadlike_actuation_force]
