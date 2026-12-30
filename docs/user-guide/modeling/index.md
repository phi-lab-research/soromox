# Physical models

Use `soromox.model` to describe a mechanism with the core installation.
Keep the returned objects when you add components. Two links with the same
name and dimensions still represent different pieces of hardware.

1. [Connect links and joints](links-and-joints.md) and couple their coordinates with springs and dampers.
2. [Choose a frame and attach inertia](frames-and-inertias.md) to place a sensor along a rod or a housing at a joint.
3. [Choose a spatial discretization](spatial-discretization.md) and inspect the resulting coordinates and integration grid.
4. [Define transmissions](transmissions.md) for coordinate drives, tendons, pushrods and pressure chambers.
5. [Choose actuator models](actuation.md) to describe actuator dynamics and tendon elasticity.
6. [Select links, joints and parameters](selections.md) to follow a branch or locate actuator inputs.

A model has one root and one incoming joint per link. Calling `attach`
returns a new graph. To create a branch, attach two children to frames on the
same parent. Use `constrain` to close a loop between existing frames while
keeping the original tree. A point closure matches the frame origins.
A weld also matches their orientations.

To hold a joint motion or strain coefficient at a fixed value, pass a
`CoordinateConstraint("hold", joint.coordinate(), target=0.0, relation="equal")`
to `spec.with_constraints(...)`.

For a closed mechanism, use `state = runtime.project_state(params, guess)` to
obtain a consistent configuration and velocity. To inspect or extract the
constraint equations at any state, call `runtime.constraint_equations(params, state)`.
See [constraint reactions](../kinematics-and-dynamics.md#interpreting-constraint-reactions)
for how to compute accelerations and forces.

See the [modeling reference](../../api/model/index.md) for the accepted
arguments and units. For a runnable dynamics example using the system
classes, follow the [Quick Start](../quick-start.md).
