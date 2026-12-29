# Physical models

Use `soromox.model` to describe a mechanism with the core installation.
Keep the returned objects when you add components. Two links with the same
name and dimensions still represent different pieces of hardware.

1. [Connect links and joints](links-and-joints.md) to build a hinged rod or an articulated arm.
2. [Choose a frame and attach inertia](frames-and-inertias.md) to place a sensor along a rod or a housing at a joint.
3. [Choose a spatial discretization](spatial-discretization.md) and inspect the resulting coordinates and integration grid.
4. [Define transmissions](transmissions.md) for joint drives, tendons, pushrods and pressure chambers.
5. [Choose actuator models and passive loads](actuation.md) to describe actuator dynamics, coordinate impedance and tendon elasticity.
6. [Select links, joints and parameters](selections.md) to follow a branch or locate actuator inputs.

A model has one root and one incoming joint per link. Calling `attach`
returns a new graph. To create a branch, attach two children to frames on the
same parent. Use `constrain` for an additional point or weld closure between
existing frames. The closure records the constraint for a solver and leaves
the original tree intact. JAX and Warp can [execute open trees](../kinematics-and-dynamics.md#kinematics-of-chains-and-trees).
They reject numerical queries for mechanisms with closures.

See the [modeling reference](../../api/model/index.md) for the accepted
arguments and units. For a runnable dynamics example using the system
classes, follow the [Quick Start](../quick-start.md).
