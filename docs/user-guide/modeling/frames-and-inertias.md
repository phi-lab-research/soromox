# Frames and inertias

Continue with the [hinged rod](links-and-joints.md#connect-two-rods-with-a-hinge).
A frame identifies both the attachment point and the local coordinate axes.

## Mount a sensor along a rod

The sensor weighs 50 g and sits 75 mm from the upper link's base along
its reference backbone. Omitting the center of mass and inertia tensor
models a point mass at the frame origin.

```python
sensor = smx.InertiaSpec("sensor", frame=upper.frame(s=0.075), mass=0.05)
loaded_arm = arm.with_inertias(sensor)
assert arm.inertias == ()
assert loaded_arm.inertias == (sensor,)
```

Use `upper.frame(fraction=0.375)` to keep the sensor at the same relative
position when the rod length changes. The two choices agree at 0.20 m.

## Mount hardware on a joint

A housing follows the parent side of the elbow. A collar on the output
shaft moves with the child. The center of mass is measured in meters from
the selected anchor and the diagonal moments are in kg·m².

```python
housing = smx.InertiaSpec(
    "housing", frame=elbow.parent_anchor, mass=0.12, com=(-0.01, 0, 0),
    inertia_com=smx.diagonal_inertia(3e-5, 4e-5, 4e-5),
)
collar = smx.InertiaSpec(
    "collar", frame=elbow.child_anchor, mass=0.08, com=(0.02, 0, 0),
    inertia_com=smx.diagonal_inertia(1e-5, 2e-5, 2e-5),
)
instrumented_arm = loaded_arm.with_inertias(housing, collar)
```

See [Frames and transforms](../../api/model/frames.md) for coordinate
bindings and [Specifications](../../api/model/specifications.md) for
the mass properties.
