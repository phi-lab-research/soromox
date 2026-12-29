# Physical models

Use `soromox.model` to describe a mechanism with the core installation.
Keep the returned objects when you add components. Two links with the same
name and dimensions still represent different pieces of hardware.

1. [Connect links and joints](links-and-joints.md) and couple their coordinates with springs and dampers.
2. [Choose a frame and attach inertia](frames-and-inertias.md) to place a sensor along a rod or a housing at a joint.
3. [Choose a spatial discretization](spatial-discretization.md) and inspect the resulting coordinates and integration grid.
4. [Define transmissions](transmissions.md) for joint drives, tendons, pushrods and pressure chambers.
5. [Choose actuator models](actuation.md) to describe actuator dynamics and tendon elasticity.
6. [Select links, joints and parameters](selections.md) to follow a branch or locate actuator inputs.

A model has one root and one incoming joint per link. Calling `attach`
returns a new graph. To create a branch, attach two children to frames on the
same parent. Use `constrain` for an additional point or weld closure between
existing frames. The closure records the constraint for a solver and leaves
the original tree intact. JAX and Warp can [execute open trees](../kinematics-and-dynamics.md#kinematics-of-chains-and-trees).
For a closed mechanism, evaluate `run.constraint_equations(params, guess)`
before projecting with `run.project_state(params, guess)`. Use
`run.constraint_dynamics(params, state, control)` for reactions or
`run.forward_dynamics(params, state, control)` for acceleration alone.
A point matches origins in world axes. A weld also matches orientation.
Reactions on redundant rows can be nonunique. Compare their total generalized
force. Bind a separate runtime for each constrained model.

See the [modeling reference](../../api/model/index.md) for the accepted
arguments and units. For a runnable dynamics example using the system
classes, follow the [Quick Start](../quick-start.md).
