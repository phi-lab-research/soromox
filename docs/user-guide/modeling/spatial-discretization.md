# Spatial discretization

Continue with the [hinged rod](links-and-joints.md#connect-two-rods-with-a-hinge)
and [sensor](frames-and-inertias.md#mount-a-sensor-along-a-rod). Run those
blocks first to define `upper`, `lower`, `material` and `loaded_arm`.
All choices here use `soromox.model` and require only the core package.

## Choose a strain basis per link

Build several models from the same physical arm. A rigid approximation
keeps the elbow motion and the sensor. For a flexible arm, give the upper
link two independent constant bending increments and the lower link one
linear bending field.

```python
rigid = loaded_arm.build(spatial_discretization=smx.GVS.rigid())
assert rigid.num_generalized_coordinates == rigid.num_generalized_velocities == 1

bend = ("kappa_z",)
model = loaded_arm.build(
    spatial_discretization={
        upper: smx.GVS.legendre(
            order=0, cells=2, strain_components=bend,
            quadrature=smx.GaussLegendre(points=5, intervals=3),
        ),
        lower: smx.GVS.legendre(order=1, strain_components=bend),
    }
)
first, second = model.link_layouts
assert first.spatial_discretization.cells == 2
assert second.spatial_discretization.basis.order == 1
assert model.num_generalized_coordinates == model.num_generalized_velocities == 5
assert first.q == slice(0, 2)
assert model.joint_layouts[1].q == slice(2, 3)
assert second.q == slice(3, 5)
assert len(first.quadrature.fractions) == 30
assert len(second.quadrature.fractions) == 5
```

The rod has four strain coefficients and one elbow angle. The two upper coefficients apply to successive halves of the link.
The elbow angle comes next. At fraction `f` along the lower link, the
curvature increment is `q[3] + q[4] * (2*f - 1)` in radians per meter.
In general the coefficients run by cell, then strain component, then
increasing polynomial degree. The state places each joint immediately
before its child link. Both layout lists follow the same traversal order,
with parents before children and siblings in declaration order. A free
root uses seven positions and six velocities, so use each layout's `.v`
slice for rates.

A single GVS choice applies to every backbone. A mapping must cover
exactly those links. For a mechanism with only prescribed body inertias,
call `spec.build()`. To restrict a rod to local xy strain, set
`strain_plane="xy"` on its `LinkSpec` and select a subset of
`("kappa_z", "sigma_x", "sigma_y")` in that order. The world mount can
still move in three dimensions.

Run the [compliant arm example](links-and-joints.md#build-a-compliant-arm)
to define `compliant_arm`. Its two revolute joints account for all coordinates.

```python
articulated = compliant_arm.build()
assert articulated.num_generalized_coordinates == articulated.num_generalized_velocities == 2
```

See [Serial kinematics](../kinematics-and-dynamics.md#serial-kinematics)
to evaluate poses and Jacobians at several points on the hinged rod.

### Choose endpoint values instead of Legendre coefficients

Keep the upper link from the example and describe the lower link by its
bending increments at the two ends. Each row gives the coefficients of
a mode in ascending Legendre order. The two modes below are `(1-x)/2`
and `(1+x)/2` for local cell coordinate x on [-1, 1].

```python
endpoints = smx.PolynomialBasis(
    name="endpoint_bending", order=1, strain_components=bend,
    coefficients=((0.5, -0.5), (0.5, 0.5)),
)
alternative = loaded_arm.build(spatial_discretization={
    upper: first.spatial_discretization,
    lower: smx.GVS(basis=endpoints),
})
assert alternative.num_generalized_coordinates == 5
```

Use fewer independent rows to reduce the number of coordinates. For
multiple components, `mode_counts` selects how many leading rows to keep
for each. Use `PolynomialBasis.interpolate` to approximate a function
at Gauss nodes before building the model.

Angular coefficients have units of rad/m by default. With
`normalize_rotation=True` they have units of radians. Each backend
divides angular modes by the editable link length in every world,
including during strain sampling, integration and tendon projection.

## Refine integration along a link

`cells` changes the number of independent strain coefficients.
`intervals` subdivides each cell for integration and `points` sets the
number of Gauss nodes in each interval. Their product must be at least
`order + 1`. Use more nodes as needed for accuracy. A `CrossSectionProfile`
adds interval boundaries at interior knots, including on a rigid rod.

```python
profile = smx.CrossSectionProfile(
    knots=(0.0, 0.4, 1.0),
    cross_sections=tuple(
        smx.CrossSection.circular(radius=r, wall_thickness=0.002)
        for r in (0.010, 0.009, 0.006)
    ),
)
tube = smx.LinkSpec(
    "tube", length=0.2, density=1050.0, cross_section=profile, material=material
)
fixed = smx.ModelSpec(tube).build(spatial_discretization=smx.GVS.rigid())
grid = fixed.link_layouts[0].quadrature
assert grid.boundaries == (0.0, 0.4, 1.0)
assert len(grid.weights) == 10
```

The grid stores normalized node positions and weights. Multiply both by
the current link length to obtain abscissas and integration weights in
meters. A length change can reuse this grid.

The [strain formulation](../../theory/rod-strain.md) explains how degree
zero relates to PCS and why a rigid rod can still be curved. See the
[reference](../../api/model/spatial_discretization.md) for valid basis and integration
parameters and [resolved layouts](../../api/model/layouts.md) for state slices.

## Spatial discretization in the draft USD profile

The SoRoMoX [USD draft](https://github.com/phi-lab-research/soromox/issues/325#issuecomment-7960661107)
stores the choice for each rod link separately from its physical geometry.
In `tests/io/usd/fixtures`, `two-link-rod-constant-linear-gvs.usda` adds
the two strain bases from the hinged rod above to
`two-link-rod-with-joint-inertias.usda`. Keep both layers together.

The standalone file sets `defaultPrim` to `TwoLinkRod`. An asset author
chooses this name. Use `stage.GetDefaultPrim()` for the standalone file.
If a scene references the rod at `/World/Manipulator`, select that prim
with `stage.GetPrimAtPath("/World/Manipulator")`. Follow the relationships
on the selected prim to find its links and their spatial discretizations.

| Where | USD property | Meaning |
|---|---|---|
| Robot | `soromox:spatialDiscretizations` | References the optional list of per-link choices. |
| Choice | `soromox:kind = "spatialDiscretization"` | Identifies a record with a link, a basis and optional quadrature settings. |
| Link initial state | `soromox:spatialDiscretization` | Identifies the single choice used to interpret this link's coordinates or rates. |

The proximal and distal links both have two strain coefficients. The proximal
values describe two cells, while the distal values describe a linear field
over one cell. Follow the choice's `soromox:link` relationship to identify
the link even when the robot lists the choices in reverse order.

The examples use OpenUSD directly. The SoRoMoX reader and writer are planned.
