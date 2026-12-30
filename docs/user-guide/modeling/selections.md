# Select links, joints and parameters

Use a colon to follow a path through a mechanism. Use commas to select
individual handles in the order you need. The model resolves the selection
once on the host, before you choose a numerical backend.

## Follow a branch

Consider a rod with a hinged elbow and two fingers. A weld joins the left
finger to the distal link. A moving knuckle connects the right finger.
Both fingers attach three quarters of the way along the distal link.
Use `distal.tip` for the fork to mount them at its end instead.

```python
import soromox.model as smx

def rod(name, length):
    return smx.LinkSpec(
        name, length=length, density=1050.0,
        cross_section=smx.CrossSection.circular(radius=0.005),
        material=smx.IsotropicMaterial(young_modulus=2e6, poisson_ratio=0.45),
    )

proximal = rod("proximal", 0.20)
distal = rod("distal", 0.15)
left = rod("left", 0.08)
right = rod("right", 0.08)
elbow = smx.JointSpec.revolute("elbow", axis=(0, 0, 1))
knuckle = smx.JointSpec.revolute("knuckle", axis=(0, 0, 1))
spec = smx.ModelSpec(proximal).attach(distal, parent=proximal.tip, joint=elbow)
fork = distal.frame(fraction=0.75)
spec = spec.attach(left, parent=fork, joint=smx.JointSpec.fixed(
    parent_xform=smx.Transform(rpy=(0, 0, 0.4)),
))
spec = spec.attach(right, parent=fork, joint=knuckle)

bend = smx.GVS.legendre(order=0, strain_components=("kappa_z",))
linear = smx.GVS.legendre(order=1, strain_components=("kappa_z",))
model = spec.build(spatial_discretization={
    proximal: bend, distal: bend, left: bend, right: linear,
})

arm = model[proximal:right]
assert arm.q_indices == (0, 1, 2, 4, 5, 6)
assert arm.q_offsets == (0, 1, 2, 3, 4, 6)
assert arm.joints == (model[elbow], model[knuckle])
assert arm.num_generalized_coordinates == arm.num_generalized_velocities == 6
```

The full configuration has seven columns. The path skips column 3, which
belongs to the left finger. The offsets give the boundaries of each block
in the selected vector. The last two entries belong to the right finger.

| Selection | Included configuration columns |
|---|---|
| `model[proximal:left]` | 0, 1, 2, 3 |
| `model[distal:right]` | 2, 4, 5, 6 |
| `model[elbow:right]` | 1, 2, 4, 5, 6 |
| `model[right:right]` | 5, 6 |
| `model[right, elbow]` | 5, 6, 1 |
| `model[proximal:distal, right]` | 0, 1, 2, 5, 6 |

Both endpoints are **inclusive**. A path starting at a link excludes its
incoming joint. Start at that joint to include it. Each compound joint
contributes all its motions. A weld or a rigid link contributes an empty
block, so adjacent offsets can be equal.

```python
mount = model.incoming_joint(left)
assert model[mount:left].q_offsets == (0, 0, 1)
assert model[distal].layout.q == slice(2, 3)
assert model[right].frame(s=0.04).owner == model[right]
```

Supply both endpoints and omit the stride. Follow the primary tree from
ancestor to descendant. Siblings have no directed path between them, even
with a closure. A tuple can combine separate branches. Each handle may
appear once after expanding all paths.

Use `v_indices` and `v_offsets` for velocities. A free base contributes
seven configuration columns and six velocity columns. The selected columns
describe storage. The world pose of a finger also depends on its ancestors.
See [Kinematics of chains and trees](../kinematics-and-dynamics.md#kinematics-of-chains-and-trees)
for how this affects the Jacobian.

For the [compound joint](links-and-joints.md#combine-joint-motions),
`state[wrist].q` has shape `(W, 2)` and `state[tilt_coordinate].q` has shape
`(W, 1)`. Use `params[tilt_coordinate].stiffness` for that motion's stiffness.
Select a strain coefficient with `link.strain_coordinate(component=..., mode=..., cell=...)`.
A selection cannot include both a coordinate and its entire joint or link.

## Identify physical inputs

A specification can belong to several builds. A view such as
`model[proximal]` belongs to exactly one. Its `owner` is the model and its
`spec` is the original specification. Passing the view to another build
raises an error even when their layouts match.

```python
fields = model.parameters
density = fields[proximal].density
assert density == fields[model[proximal]].density
assert density.owner is model
assert density.shape == ()
assert fields[proximal,].density.shape == (1,)
assert fields[proximal, distal].density.shape == (2,)
assert fields[elbow, knuckle].axis.shape == (2, 3)
```

Each reference identifies a physical input and can serve as a dictionary
key. Its shape excludes the world axis. A tuple keeps the entity axis,
including a tuple of one. All targets must have the same kind and support
the requested field with the same shape. For example, use
`fields[right].cross_section_radius` for the circular finger. Select `mass` on
a body with prescribed inertia or on a separate attached inertia.

## Locate actuator commands and memory

Select actuators directly because one drive can span several links. Here
a joint motor has no memory and a tendon drive has one filter state.

```python
motor = smx.ActuatorSpec(
    "motor",
    transmission=smx.CoordinateTransmission(elbow.coordinate()),
    model=smx.DirectEffort(),
)
span = smx.Span(right.base, right.tip)
pull = smx.ActuatorSpec(
    "pull", transmission=smx.Tendon(span), model=smx.DirectEffort(),
    command_filter=smx.FirstOrderFilter(0.02),
)
driven = spec.with_actuators(motor, pull).build(spatial_discretization=bend)
assert driven.parameters[pull].time_constant.shape == ()
drives = driven[pull, motor]
assert drives.u_indices == (1, 0)
assert drives.u_offsets == (0, 1, 2)
assert drives.actuator_state_indices == (0,)
assert drives.actuator_state_offsets == (0, 1, 1)
```

Each map follows the supplied order. The memory offsets count one filter state
per filtered input followed by the model state once per drive. See the
[selection reference](../../api/model/selections.md) and the
[actuation guide](actuation.md).
