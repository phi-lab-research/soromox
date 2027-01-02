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

Use `FixedRatioTransmission(hinge.coordinate(), gear=-2.0)` for a single
joint motion. A fixed ratio for each input lets you combine the motion with a
bending coefficient of the rod defined above.

```python
hinge = smx.JointSpec.revolute("hinge", axis=(0, 0, 1))
transmission = smx.FixedRatioTransmission(
    coordinates=(hinge.coordinate(), rod.strain_coordinate(component="kappa_z")),
    coefficients=(1.0, -0.2),
    offset=0.01,
    coordinate_unit="rad",
)
```

The output starts at 0.01 rad when both inputs are zero. The offset changes
only the position. Each coefficient converts its input into the output unit. Specify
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

Use `turns=4` to keep the winding count when the rod length changes.
With fixed pitch, the helix must still meet the outlet after a length edit.

Use `run.route_geometry(params, state, span)` to inspect the route in world
coordinates. For guides, wraps and custom profiles, see the
[transmission reference](../../api/model/transmissions.md).

### Restrict a span to a channel

A channel describes where the tendon centerline may pass. Its center follows
the principal axes of the rod cross section, including twist. The channel
angle is relative to those axes. Both anchors must lie inside or on its
boundary. Each channel span belongs to one link. Join the outlet of one
link to the inlet of the next with an explicit crossing span.

```python
channel = smx.routing.Channel(
    cross_section=smx.CrossSection.circular(radius=0.001),
    offset_yz=(0.003, 0.0),
)
guided = smx.Span(inlet, outlet, routing=smx.routing.ShortestPath(constraint=channel))
```

The model checks the rod envelope over the entire reference span, including
profile knots. The channel does not remove mass from the rod. Execution of
constrained routes requires a shortest path solver. Both backends raise
`UnsupportedQueryError` for this query until that solver is available.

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
