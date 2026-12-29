# Links and joints

## Connect two rods with a hinge

The elbow rotates about its local z axis. Each mounting transform gives
the joint anchor in the corresponding endpoint frame, measured in meters.
The parent endpoint here is the upper rod's tip. The child endpoint is the
lower rod's base.

```python
import soromox.model as smx

cross_section = smx.CrossSection.circular(radius=0.008)
material = smx.IsotropicMaterial(young_modulus=2e6, poisson_ratio=0.45)
upper = smx.LinkSpec(
    "upper", length=0.20, density=1050.0, cross_section=cross_section, material=material
)
lower = smx.LinkSpec(
    "lower", length=0.15, density=1050.0, cross_section=cross_section, material=material
)
elbow = smx.JointSpec.revolute(
    "elbow",
    parent_xform=smx.Transform(xyz=(0.010, 0.0, 0.0)),
    child_xform=smx.Transform(xyz=(-0.005, 0.0, 0.0)),
    axis=(0.0, 0.0, 1.0),
)
arm = smx.ModelSpec(root=upper).attach(lower, parent=upper.tip, joint=elbow)
```

Omitting the root joint fixes the first link to the world. Supply
`root_joint=smx.JointSpec.free()` for a spatial floating base or
`root_joint=smx.JointSpec.planar()` for motion in the xy plane.
Omitting the joint on a child connection welds the two endpoints.

## Couple coordinates

Add a passive spring and damper between the hinge and a bending mode.
The order of the coordinates sets the order of the matrix rows and columns.

```python
brace = smx.CoordinateImpedance(
    "brace", coordinates=(elbow.coordinate(), lower.strain_coordinate(component="kappa_z")),
    rest=(0.0, 0.0), stiffness=((0.5, -0.5), (-0.5, 0.5)), damping=((0.02, 0.0), (0.0, 0.01)),
)
model = arm.with_passive_elements(brace).build(
    spatial_discretization=smx.GVS.legendre(
        order=0, strain_components=("kappa_z",), normalize_rotation=True,
    )
)
```

Here both coordinates use radians. The brace adds to the rod's material
elasticity. Check the [basis and normalization](spatial-discretization.md)
when choosing units for stiffness, damping and rest values.

## Build a compliant arm

When body inertias are known, give each link its mass, center of mass,
inertia about that center and tip position. Here the two bodies are rigid
and the joints provide compliance. The shoulder connects the first body
to the world.

```python
import soromox.model as smx

upper_body = smx.LinkSpec(
    "upper", mass=1.0, com=(0.25, 0, 0),
    inertia_com=smx.diagonal_inertia(0.02, 0.03, 0.04), tip=(0.50, 0, 0),
)
forearm = smx.LinkSpec(
    "forearm", mass=0.8, com=(0.20, 0, 0),
    inertia_com=smx.diagonal_inertia(0.01, 0.02, 0.02), tip=(0.40, 0, 0),
)
shoulder = smx.JointSpec.revolute("shoulder", axis=(0, 0, 1), stiffness=0.5)
hinge = smx.JointSpec.revolute("hinge", axis=(0, 1, 0), stiffness=0.3)
compliant_arm = smx.ModelSpec(upper_body, root_joint=shoulder).attach(
    forearm, parent=upper_body.tip, joint=hinge
)
```

See [Specifications](../../api/model/specifications.md) for the joint
factories and [Cross Sections and Materials](../../api/model/cross_sections.md) for
rod geometry.
