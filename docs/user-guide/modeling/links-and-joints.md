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

## Combine joint motions

A compound joint connects two links through ordered motions. Using the rods
above, rotate about z and then about the moving y axis. The wrist has two
coordinates. Its parent and child anchors enclose both motions.

```python
yaw = smx.JointSpec.revolute("yaw", axis=(0, 0, 1))
pitch = smx.JointSpec.revolute("pitch", axis=(0, 1, 0), stiffness=0.1)
wrist = smx.JointSpec.compound("wrist", motions=(yaw, pitch))
tilt = wrist.coordinate(motion=pitch)
mechanism = smx.ModelSpec(upper).attach(lower, parent=upper.tip, joint=wrist)
model = mechanism.build(
    spatial_discretization=smx.GVS.legendre(order=0, strain_components=("kappa_z",))
)
```

=== "JAX"

    ```python
    run = model.prepare(backend="jax", device="cpu", num_worlds=2)
    ```

=== "Warp"

    ```python
    run = model.prepare(backend="warp", device="cpu", num_worlds=2)
    ```

```python
params = run.parameters()
state = run.state(params)
assert state[wrist].q.shape == (2, 2)
assert state[tilt].q.shape == (2, 1)
assert params[tilt].stiffness.shape == (1,)  # Shared across both worlds
```

For a pivot offset, give an inner motion identical `parent_xform` and
`child_xform` values. Give a massive yoke or an intermediate branch its own
link. Each motion needs independent inertia from the mechanism or armature
for an unconstrained solve.

A screw rotates and translates along one axis. For example,
`smx.JointSpec.screw("lead", axis=(0, 0, 1), pitch=-0.002)` translates
−2 mm per positive radian. Use a screw alone or as one motion of a compound
joint. A screw uses one coordinate. A revolute and a prismatic motion in
a cylindrical joint can move independently.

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
