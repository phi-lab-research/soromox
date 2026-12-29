# Actuators and passive loads

An actuator combines a [transmission](transmissions.md) with an actuator model.
The model converts commands and internal state into efforts. Passive elements
such as springs respond to the mechanism without a command.

These examples declare and validate the model with the core package.
Force evaluation and time integration require solver support.

## Choose an actuator model

Use `DirectEffort` to pass the input to the transmission in its effort unit.
Add a `FirstOrderFilter` to smooth the command before the model sees it.
The same filter works for tension in newtons, pressure in pascals and signed
joint torque in newton metres.

For limited command $u$ and time constant $\tau$, the filtered command $x$
follows $\dot{x} = (u - x) / \tau$. Integrate it with the plant. A sampled
actuator reads $x$ at its own ticks. Effort limits apply after the model.
Starting from rest, the flexor reaches about 0.63 N after 20 ms for a 1 N step.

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
    model=smx.DirectEffort(),
    command_filter=smx.FirstOrderFilter(time_constant=0.02),
    command_ranges=((0.0, 10.0),),
)
valve = smx.ActuatorSpec(
    "valve", transmission=smx.Chamber(span, area=2e-5),
    model=smx.DirectEffort(),
    command_filter=smx.FirstOrderFilter(time_constant=0.05),
)
pusher = smx.ActuatorSpec(
    "pusher", transmission=smx.Pushrod(span),
    model=smx.DirectEffort(),
)
assert valve.command_units == ("Pa",)
assert pusher.num_actuator_states == 0
spec = smx.ModelSpec(rod, actuators=(flexor,))
model = spec.build(spatial_discretization=smx.GVS.legendre(order=0))
assert (model.num_control_inputs, model.num_actuator_states, model.num_efforts) == (1, 1, 1)
```

This model uses the flexor. To switch to the valve use
`spec.with_actuators(valve)`. For a passive tendon, replace the drive with
an `ElasticTendon`. It carries tension only when taut.

```python
spring = smx.ElasticTendon(flexor.transmission, rest_length=0.19, stiffness=500.0)
passive = spec.with_actuators().with_passive_elements(spring)
```

## Couple two joints with springs

`CoordinateImpedance` couples scalar joints and strain coefficients. The order
of `coordinates` determines the order of the rest positions and the rows
and columns of both matrices. Set the elasticity of a deformable link
through its material and cross section.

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
    "motor", transmission=smx.JointEffort(shoulder), model=smx.DirectEffort(),
)
springs = smx.CoordinateImpedance(
    "springs", coordinates=(shoulder, elbow), rest=(0.0, 0.0),
    stiffness=((0.5, -0.1), (-0.1, 0.3)),
    damping=((0.02, 0.0), (0.0, 0.01)),
)
arm = smx.ModelSpec(upper, root_joint=shoulder, actuators=(motor,))
arm = arm.attach(lower, parent=upper.tip, joint=elbow).with_passive_elements(springs)
assert arm.build().num_control_inputs == 1
```

## Couple a hinge to a bending mode

A brace can resist the relative displacement between the elbow and a
bending coefficient of the rod defined above. Here both coordinates use
radians because the strain basis normalizes angular strain by link length.
The stiffness matrix penalizes the difference between them.

```python
bend = rod.strain_coordinate(component="kappa_z", mode=0, cell=0)
brace = smx.CoordinateImpedance(
    "brace", coordinates=(elbow, bend), rest=(0.0, 0.0),
    stiffness=((0.5, -0.5), (-0.5, 0.5)),
    damping=((0.02, -0.02), (-0.02, 0.02)),
)
braced = smx.ModelSpec(rod, root_joint=elbow).with_passive_elements(brace)
braced_model = braced.build(
    spatial_discretization=smx.GVS.legendre(
        order=1, strain_components=("kappa_z",), normalize_rotation=True,
    )
)
assert braced_model.num_generalized_velocities == 3
```

`cell` and `mode` default to zero. Each mode index belongs to one
component within a cell. Select another coefficient with the same
method to couple two cells, components or links. The selector follows
the basis chosen at build time. Check the units of the rest values and
matrices when changing basis or normalization. With the default angular
normalization disabled, curvature coefficients use radians per metre.

The brace adds to the rod's material elasticity. In the declared coordinate
order its contribution to `passive_force` is `K @ (q - rest) + D @ v`.
Supply symmetric positive semidefinite matrices. Each target can appear
once per element. Different elements may share a coordinate. A rigid
link or missing coefficient raises an error at build time. Free and
planar base poses cannot be selected.

## Describe a custom actuator model

The custom actuator model accepts two voltages and a shared
dimensionless command. It stores two currents and two temperatures. Its
first torque acts on the shoulder and its second on the elbow. The
component name and version identify the evaluator on each backend.

```python
actuator_model = smx.CustomActuatorModel(
    name="dual_motor", version="1",
    parameters=(smx.FieldSpec("gain", "1", (1.0, 1.2)),),
    command_units=("V", "V", "1"),
    effort_units=("Nm", "Nm"),
    state=(
        smx.FieldSpec("current", "A", (0.0, 0.0)),
        smx.FieldSpec("temperature", "K", (293.0, 293.0)),
    ),
    measurements=("rate",),
)
pair = smx.ActuatorSpec(
    "pair", transmission=(smx.JointEffort(shoulder), smx.JointEffort(elbow)), model=actuator_model,
)
coupled = arm.with_actuators(pair).build()
assert (pair.num_control_inputs, pair.num_actuator_states, pair.num_efforts) == (3, 4, 2)
assert (coupled.num_control_inputs, coupled.num_actuator_states, coupled.num_efforts) == (3, 4, 2)
```

A command filter adds one independent state per input, in command order,
before the model's own state. The inputs share the time constant and the
numeric initial value, expressed in each input's unit. The three commands
below add three filter states to the four physical states in the model.

```python
filtered_pair = smx.ActuatorSpec(
    "filtered_pair", transmission=pair.transmissions, model=actuator_model,
    command_filter=smx.FirstOrderFilter(time_constant=0.01),
)
assert filtered_pair.num_actuator_states == 7
```

`with_actuators` returns a new specification with the supplied drives in
order. It replaces the original motor and retains the springs.
`with_passive_elements` likewise replaces the passive elements. See the
[actuator reference](../../api/model/actuators.md) for ranges, sampling
and output timing.
