# Actuators and passive loads

An actuator combines a [transmission](transmissions.md) with an actuator model.
The model converts commands and internal state into efforts. Passive elements
such as springs respond to the mechanism without a command.

These examples declare and validate the model with the core package.
Force evaluation and time integration require solver support.

## Choose an actuator model

For the same rod geometry, a tension filter accepts a command in newtons
and a pressure filter accepts a command in pascals. Each filter adds one
state. A direct drive transmits the commanded effort without memory.

For a filter with time constant $\tau$, the effort $e$ follows the limited
command $u$ according to $\dot{e} = (u - e) / \tau$. Starting from rest, a
1 N step gives about 0.63 N after one time constant. The flexor below
reaches that point after 20 ms.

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
    model=smx.FilteredTension(time_constant=0.02),
    command_ranges=((0.0, 10.0),),
)
valve = smx.ActuatorSpec(
    "valve", transmission=smx.Chamber(span, area=2e-5),
    model=smx.FilteredPressure(time_constant=0.05),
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
springs = smx.JointImpedance(
    "springs", joints=(shoulder, elbow), rest=(0.0, 0.0),
    stiffness=((0.5, -0.1), (-0.1, 0.3)),
    damping=((0.02, 0.0), (0.0, 0.01)),
)
arm = smx.ModelSpec(upper, root_joint=shoulder, actuators=(motor,))
arm = arm.attach(lower, parent=upper.tip, joint=elbow).with_passive_elements(springs)
assert arm.build().num_control_inputs == 1
```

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

`with_actuators` returns a new specification with the supplied drives in
order. It replaces the original motor and retains the springs.
`with_passive_elements` likewise replaces the passive elements. See the
[actuator reference](../../api/model/actuators.md) for ranges, sampling
and output timing.
