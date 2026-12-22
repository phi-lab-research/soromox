# Physical models

Use `soromox.model` to describe a mechanism before selecting a numerical backend.
A model has one root and one incoming joint per link. Additional constraints
close loops without changing which joint belongs to each link.

## Mount a sensor on a hinged rod

The hinge has an offset on each side. The sensor sits 75 mm from the base of
the first link, measured along the reference backbone. Use `fraction=0.375`
instead of `s=0.075` to preserve its relative position when the rod length changes.

```python
import soromox.model as smx

section = smx.CrossSection.circular(radius=0.008)
material = smx.IsotropicMaterial(young_modulus=2e6, poisson_ratio=0.45)
upper = smx.LinkSpec(
    "upper", length=0.20, density=1050.0, section=section, material=material
)
lower = smx.LinkSpec(
    "lower", length=0.15, density=1050.0, section=section, material=material
)
elbow = smx.JointSpec.revolute(
    "elbow",
    parent_xform=smx.Transform(xyz=(0.010, 0.0, 0.0)),
    child_xform=smx.Transform(xyz=(-0.005, 0.0, 0.0)),
    axis=(0.0, 0.0, 1.0),
)
arm = smx.ModelSpec(root=upper).attach(lower, parent=upper.tip, joint=elbow)
sensor = smx.InertiaSpec("sensor", frame=upper.frame(s=0.075), mass=0.05)
loaded_arm = arm.with_inertias(sensor)
```

`arm` and `loaded_arm` share the same links and joints. Only `loaded_arm`
includes the sensor. Use `elbow.parent_anchor` to mount a housing on the parent
side or `elbow.child_anchor` to mount a collar on the moving side.

## API reference

::: soromox.model
