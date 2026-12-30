# Transmissions

A transmission defines the coordinate on which an effort acts. The
[actuator model](actuation.md) determines how much effort the drive supplies.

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

## Drive joint and strain coordinates

Use `CoordinateTransmission(hinge.coordinate(), gear=-2.0)` for a single
joint motion. An affine transmission can combine that motion with a
bending coefficient of the rod defined above.

```python
hinge = smx.JointSpec.revolute("hinge", axis=(0, 0, 1))
transmission = smx.CoordinateTransmission.affine(
    coordinates=(hinge.coordinate(), rod.strain_coordinate(component="kappa_z")),
    coefficients=(1.0, -0.2),
    coordinate_unit="rad",
)
```

Each coefficient converts its input into the output unit. Specify
`coordinate_unit` for strain coefficients, whose units depend on the basis,
and when mixing angles and distances. For a compound joint, select one
motion with `wrist.coordinate(motion=hinge)`.

## Choose a routing model

Omitting `routing` selects `ShortestPath()`, the straight chord between the
anchors. It can leave the rod as the backbone bends. A prescribed profile
follows the rod in its material frame. This helix makes four turns over
the 20 cm rod.

```python
chord = smx.Span(inlet, outlet)
assert chord.routing == smx.routing.ShortestPath()
helix = smx.routing.PrescribedPath.helical(radius=0.003, pitch=0.05)
wound = smx.Span(inlet, outlet, routing=helix)
```

Specify `turns=4` in place of `pitch=0.05` to preserve the winding count
when the length changes. With fixed pitch, length edits must add or remove
whole turns so the outlet stays attached. A sloped linear profile requires
the original span length. Geometry and actuation queries report invalid
input in each affected world.

For a custom profile, supply `CustomProfile.evaluate`
as a function of span fraction and the declared parameter fields. It returns
the offset and its derivative with respect to fraction in meters. Binding
samples the function on the rod grid and splits integration at breakpoints.

To edit a span defined with a `CustomProfile`, call
`params = run.update_route_profile(params, custom_span, profiles)`.
Supply one shared profile or one per local world with the original endpoints
and breakpoints. This call resamples the profile on the host, so make edits
before tracing or capture. Mechanics and rendering use the updated samples.

Use `run.route_geometry(params, state, span)` to obtain world positions
from entrance to exit for rendering. A chord has two samples. A prescribed
span includes its anchors and the material samples between them.
For heterogeneous Warp worlds pass a mapping such as
`{first_model: first_span, second_model: second_span}` in place of `span`.
The result maps each model to its samples in local world order.

Measure a prescribed profile from its entrance even for a reversed span.
For piecewise linear offsets, supply increasing knots from 0 to 1. Match
both anchors. Use a [route](../../api/model/transmissions.md) to combine
spans with guides, cylinder wraps or an initial spool. A wrap is lossless
by default. Use `Capstan` for static and sliding friction at a bend or
`Attenuation` for distributed sliding loss along a prescribed span.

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
