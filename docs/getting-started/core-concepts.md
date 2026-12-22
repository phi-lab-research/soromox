# Core concepts

## Describe a mechanism

A [physical model](../user-guide/modeling/index.md) records what is
connected, where the connections are mounted and how mass is distributed.
In `soromox.model`, a `LinkSpec` describes a rod or a body, a `JointSpec`
describes relative motion and a `ModelSpec` connects them. A frame locates
a point and its axes, for example the mounting point of a sensor.

## Choose the coordinates

Call [ModelSpec.build](../api/model/specifications.md#soromox.model.ModelSpec.build)
to obtain a `Model`. Its spatial discretization defines how each rod can
change shape. The same physical arm can have one elbow angle in a rigid
approximation and five coordinates when both links bend. See the
[worked example](../user-guide/modeling/spatial-discretization.md).

## Run a simulation

The [first simulation](../user-guide/quick-start.md) uses the existing
`soromox.systems` interface. Its constructors take their own system
parameters. These solvers do not yet consume the new `Model` or `ModelSpec`.
The system class `soromox.systems.GVS` runs simulations. The similarly named
`soromox.model.GVS` describes a spatial discretization.

| Quantity | Meaning in the simulation |
|---|---|
| Configuration `q` | Joint positions and strain coefficients describing shape and placement |
| Velocity `v` | Generalized rates. A floating base uses three angular velocities for four quaternion entries. |
| State | Time and the packed configuration, velocity and any auxiliary variables |
| Control input `u` | Values supplied to the plant, such as motor commands or tendon tensions |
| Controller | A policy that computes those inputs from observations and references |

A kinematics or dynamics query evaluates a quantity at the supplied state.
A rollout advances the state and saves samples. A controller can supply a new
command as the state changes.

## Choose where the work runs

The backend selects an implementation of a supported operation. The
device determines where it runs. See [Devices and backends](../user-guide/execution-devices-and-backends.md)
for CPU and GPU selection and the operations supported on each.
