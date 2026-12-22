# Actuators and passive loads

An actuator combines an effort law with a transmission. For example, a
tension filter describes how a motor responds to a command. A tendon
describes where the resulting tension acts. A passive spring needs no
command.

These examples use the core package to declare and validate physical models.
They require no device or numerical backend. Evaluating the forces and
advancing the actuator state require future solver support.

## Add a tendon to a rod

Place the tendon 3 mm from the centerline along the material y axis.
The zero slope keeps this offset constant as the rod bends.

```python
import soromox.model as smx

rod = smx.LinkSpec(
    "rod", length=0.20, density=1050.0,
    cross_section=smx.CrossSection.rectangular(height=0.012, width=0.008),
    material=smx.IsotropicMaterial(young_modulus=2e6, poisson_ratio=0.45),
)
offset = (0.003, 0.0)
inlet = rod.frame(fraction=0.0, offset_yz=offset)
outlet = rod.frame(fraction=1.0, offset_yz=offset)
parallel = smx.routing.PrescribedPath.linear(intercept_yz=offset)
span = smx.Span(inlet, outlet, routing=parallel)
flexor = smx.ActuatorSpec(
    "flexor",
    transmission=smx.Tendon(span),
    law=smx.FilteredTension(time_constant=0.02),
    command_ranges=((0.0, 10.0),),
)
spec = smx.ModelSpec(rod, actuators=(flexor,))
model = spec.build(spatial_discretization=smx.GVS.legendre(order=0))
assert model.link_layouts[0].spatial_discretization.basis.order == 0
assert (model.nu, model.num_actuator_states, model.num_efforts) == (1, 1, 1)
```

The command and the filtered tension are in newtons. The time constant
is 20 ms. The activation state adds one scalar alongside the mechanical
coordinates.

In the [draft USD profile](spatial-discretization.md#spatial-discretization-in-the-draft-usd-profile),
the span follows its link's spatial discretization. In `tests/io/usd/fixtures`,
three layers share the standalone root `/TendonDrivenRod`.

- `tendon-driven-rod.usda` defines the stem, tendon and actuator.
- `tendon-driven-rod-with-sensor.usda` adds a sensor at 75 mm and leaves
  the spatial discretization to the application.
- `tendon-driven-rod-rigid.usda` adds a `spatialDiscretization` record with
  an `emptyBasis`, equivalent to `GVS.rigid()`. The tendon and sensor remain
  attached to the same stem.

Keep the three files together so OpenUSD can resolve the sublayers.

### Choose how the tendon travels between anchors

Omitting `routing` selects the straight chord between the anchors. Supply a
lumen to constrain the shortest path. Choose a prescribed profile to follow
material points along the rod. The helix below makes four complete turns
over the 20 cm rod, so it reaches the same outlet as the parallel profile.

```python
chord = smx.Span(inlet, outlet)
lumen = smx.routing.CircularLumen(links=(rod,), radii=(0.004,))
inside = smx.Span(inlet, outlet, routing=smx.routing.ShortestPath(lumen=lumen))
helix = smx.routing.PrescribedPath.helical(radius=0.003, pitch=0.05)
wound = smx.Span(inlet, outlet, routing=helix)
```

Measure profile distance from the entrance, even when routing from tip
to base. For a piecewise linear offset, give increasing knots from 0 to 1.
Each profile must match the offsets at both anchors.

Use a [route](../../api/model/tendons.md) to combine spans with guides,
cylinder wraps or an initial spool. A wrap is lossless by default.
Use `Capstan` at a bend to specify static and kinetic friction, or
`Attenuation` for distributed sliding loss along a constrained span.

## Couple two joints with springs

The shoulder motor accepts one torque command in Nm. The off-diagonal
stiffness terms couple the shoulder and elbow. Declare the stiffness here
only once to avoid counting it again on the joints.

```python
upper = smx.LinkSpec(
    "upper", mass=1.0, com=(0.25, 0, 0),
    inertia_com=smx.diagonal_inertia(0.02, 0.03, 0.04), tip=(0.50, 0, 0),
)
lower = smx.LinkSpec(
    "lower", mass=0.8, com=(0.20, 0, 0),
    inertia_com=smx.diagonal_inertia(0.01, 0.02, 0.02), tip=(0.40, 0, 0),
)
shoulder = smx.JointSpec.revolute("shoulder", axis=(0, 0, 1))
elbow = smx.JointSpec.revolute("elbow", axis=(0, 1, 0))
motor = smx.ActuatorSpec(
    "motor", transmission=smx.JointEffort(shoulder), law=smx.DirectEffort(),
)
springs = smx.JointImpedance(
    "springs", joints=(shoulder, elbow), rest=(0.0, 0.0),
    stiffness=((0.5, -0.1), (-0.1, 0.3)),
    damping=((0.02, 0.0), (0.0, 0.01)),
)
arm = smx.ModelSpec(upper, root_joint=shoulder, actuators=(motor,))
arm = arm.attach(lower, parent=upper.tip, joint=elbow).with_passive_elements(springs)
assert arm.build().nu == 1
```

## Describe a custom law

This example describes a provider that accepts two voltages and a shared
dimensionless command. It stores two currents and two temperatures. Its
first torque acts on the shoulder and its second on the elbow. The provider
declaration records the interface for an implementation supplied separately.

```python
law = smx.CustomLaw(
    provider=smx.ProviderSpec(name="dual_motor", version="1", backends=("jax", "warp")),
    command_units=("V", "V", "1"),
    effort_units=("Nm", "Nm"),
    state=(
        smx.ProviderField("current", "A", (0.0, 0.0)),
        smx.ProviderField("temperature", "K", (293.0, 293.0)),
    ),
    measurements=("rate",),
)
pair = smx.ActuatorSpec(
    "pair", transmission=(smx.JointEffort(shoulder), smx.JointEffort(elbow)), law=law,
)
coupled = arm.with_actuators(pair).build()
assert (coupled.nu, coupled.num_actuator_states, coupled.num_efforts) == (3, 4, 2)
```

`with_actuators` returns a new specification with the supplied drives in
order. It replaces the original motor and retains the springs.
`with_passive_elements` likewise replaces the passive elements. See the
[actuator reference](../../api/model/actuators.md) for ranges, sampling
and output timing.
