# Transmissions

A transmission defines the coordinate on which an effort acts. Use
`JointEffort` for a geared joint, `FixedTransmission` for a weighted sum of
joint coordinates, or a route through the mechanism for axial force or
pressure. The [actuator model](actuation.md) determines how much effort the
drive supplies.

## Reuse a route for different drives

Place a span 3 mm from the rod centerline along the material y axis.
A prescribed profile with zero slope keeps that offset as the rod bends.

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
pull = smx.Tendon(span)
push = smx.Pushrod(span)
chamber = smx.Chamber(span, area=2e-5)
assert pull.coordinate_scale == -1
assert push.coordinate_scale == 1
assert chamber.effort_unit == "Pa"
assert chamber.coordinate_scale == 2e-5
```

These are three alternatives for the same geometry. For a route of length
$L$ and constant effective area $A$, the effort does positive work as
the corresponding coordinate increases.

| Transmission | Coordinate | Effort |
|---|---|---|
| Tendon or tensile muscle | $-L$ | Tension in N |
| Pushrod | $L$ | Compression in N |
| Pressure chamber | $A L$ | Pressure in Pa |

The chamber accounts for area once, in its volume coordinate. Supply
a single span or a serial `Route` of spans and guides for a chamber or
pushrod. These support lossless routing. Tensile drives also support
pulley branches, cylinder wraps, spools and friction.

## Choose a routing model

Omitting `routing` selects the straight chord between the anchors. To minimize
length subject to channel walls, pass a constraint to `ShortestPath`.
Here the rectangular channel has a half height of 4 mm, so both anchors
at 3 mm lie inside. A prescribed helix makes four turns over the 20 cm rod.

```python
chord = smx.Span(inlet, outlet)
channel = smx.CrossSection.rectangular(height=0.008, width=0.004)
lumen = smx.routing.Lumen(links=(rod,), cross_sections=(channel,))
inside = smx.Span(inlet, outlet, routing=smx.routing.ShortestPath(constraint=lumen))
helix = smx.routing.PrescribedPath.helical(radius=0.003, pitch=0.05)
wound = smx.Span(inlet, outlet, routing=helix)
```

A lumen uses one centered circular, rectangular or elliptical region per
link. Its angle follows the rod cross section plus the channel's own
rotation. The region must fit the rod or its cavity at every profile knot.
A span may cross a weld. Split it at guides to cross moving joints.

For other admissible regions, pass a name, version, links and physical
parameters to `routing.CustomConstraint`. The model checks link order and endpoint
ownership. The custom implementation must check geometric feasibility,
including the endpoints, when a backend evaluates the constraint.

```python
region = smx.routing.CustomConstraint(
    name="offset_channel", version="1", links=(rod,),
    parameters=(smx.FieldSpec("center_yz", "m", offset),),
)
constrained = smx.Span(inlet, outlet, routing=smx.routing.ShortestPath(constraint=region))
```

The name and version identify the evaluator for this kind of constraint.
The declaration is independent of device and derivative support.

Measure a prescribed profile from its entrance even for a reversed span.
For piecewise linear offsets, supply increasing knots from 0 to 1. Match
both anchors. Use a [route](../../api/model/transmissions.md) to combine
spans with guides, cylinder wraps or an initial spool. A wrap is lossless
by default. Use `Capstan` for static and sliding friction at a bend or
`Attenuation` for distributed sliding loss along a constrained span.

## Inspect the tendon example in USD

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
