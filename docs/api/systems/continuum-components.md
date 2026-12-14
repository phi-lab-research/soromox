# Continuum Robot Components

PCS and GVS use the same public vocabulary for continuum links, cross-sections,
isotropic materials, and joints. This page describes the physical meaning and
ownership of those shared components. For construction, immutable replacement,
and gradient-based identification workflows, see
[Parameters and Optimization](../../user-guide/parameters-and-optimization.md).

## Selecting strain components

Use `strain_components` to choose which physical strains can vary. List each
name once, in the order shown. An omitted strain stays at its reference value.

| Model | Canonical order |
| --- | --- |
| Spatial PCS, I-SUPPORT, GVS | `kappa_x`, `kappa_y`, `kappa_z`, `sigma_x`, `sigma_y`, `sigma_z` |
| Planar PCS, planar HSA | `kappa_z`, `sigma_x`, `sigma_y` |

For example, to allow bending about the local z axis and axial extension
along the local x axis, use `("kappa_z", "sigma_x")`. Reversing the names
raises a `ValueError`.

### PCS

A flat tuple applies to every segment. A nested tuple must have one entry
per segment. Use `None` (the default) for all components and `()` for none.

```python
from soromox.systems import PCSStructure, PlanarPCSStructure

shared = PCSStructure(strain_components=("kappa_z", "sigma_x"))
individual = PlanarPCSStructure(
    strain_components=(("kappa_z", "sigma_x"), (), ("kappa_z",)),
)
```

The planar example has three segments and three coordinates. The first
segment bends and extends, the second stays at its reference strain, and the
third bends. For I-SUPPORT, count the PCS segments after subdivision,
including rigid connectors. Rigid connectors always stay rigid.

### GVS

Set `strain_components` on each link's strain parameterization. For a fixed
basis, give one order for all selected components or one order per name.

```python
from soromox.systems import FixedBasisStrainParameterization

field = FixedBasisStrainParameterization(
    family="legendre", strain_components=("kappa_z", "sigma_x"), order=(2, 0)
)
```

This link has three bending coefficients followed by one axial coefficient.
Use `field.coordinate_names` to inspect their order. For a sum, each field
follows canonical order internally and the coordinate blocks follow the
order of the fields. See the [GVS guide](gvs/gvs.md#segment-specs).

## Model composition

Continuum-system parameters use shallow composition:

```text
PCSParams / PlanarPCSParams
└── link: ContinuumLinkParams
    └── cross_section: CrossSectionParams

GVSParams
└── segments[i]: GVSSegmentParams
    ├── joint: GVSJointParams
    ├── link: GVSLinkParams
    └── strain_parameterization: StrainParameterization
```

The hierarchy expresses physical ownership rather than a different material
model for every system. A link owns its geometry, reference strain, mass
properties, stiffness, and damping. A GVS joint separately owns joint
stiffness and damping. System parameters own gravity. The model owns a fixed base pose.

## Cross-sections

PCS uses solid circular links with a constant radius. In GVS, each link can
be solid or hollow. Specify each dimension in metres as a positive number
or use `LinearProfile(base, tip)` to taper it along the link. Choose a positive
wall thickness that leaves a cavity along the entire link.

| GVS link | Outer dimensions | Cavity with `wall_thickness=t` |
|---|---|---|
| `LinkSpec.circular` | `radius` | Subtract `t` from the radius. |
| `LinkSpec.rectangular` | `height` along local y, `width` along local z | Subtract `2*t` from each dimension. |
| `LinkSpec.elliptical` | `semi_major` along local y, `semi_minor` along local z | Subtract `t` from each semiaxis. |

For an elliptical tube, the wall thickness measured normal to the boundary
can vary around the perimeter. If you know the cavity dimensions, use
`inner_semiaxes=(inner_y, inner_z)` instead of `wall_thickness`. The inner
and outer ellipses share a center and axes but can have different aspect
ratios. Both inner dimensions must stay positive and strictly smaller than
the corresponding outer dimensions along the entire link.

```python
from soromox.systems import (
    LinearProfile, LinkSpec, RodConstitutiveLaw,
    TorsionRodModel, TransverseShearRodModel,
)

properties = dict(
    length=0.2,
    density=1000.0,
    young_modulus=1.0e6,
    shear_modulus=3.4e5,
    material_damping_coefficient=1.0e4,
    reference_strain=[0, 0, 0, 1, 0, 0],
)
circular = LinkSpec.circular(radius=0.012, **properties)
tapered_rectangle = LinkSpec.rectangular(
    height=LinearProfile(base=0.03, tip=0.02), width=0.025, **properties
)

tube_law = RodConstitutiveLaw(
    transverse_shear=TransverseShearRodModel.EFFECTIVE_AREA,
    torsion=TorsionRodModel.SAINT_VENANT,
)
tube = LinkSpec.elliptical(
    semi_major=0.015,
    semi_minor=0.010,
    inner_semiaxes=(0.012, 0.008),
    constitutive_law=tube_law,
    **properties,
)
```

All tubes require the [shear and torsion choices](#rod-constitutive-laws)
shown in `tube_law`. Omit both cavity arguments for a solid link.
Rebuild the model to switch between solid and hollow sections.

Use `robot.cross_section_geometry(q, s)` to inspect the geometry used for
mechanics and rendering. It returns `(geometry, outer_dimensions, inner_dimensions)`
in the local axes above. The inner dimensions are `None` for an entirely
solid robot and zero at solid links in a mixed robot. PCS stores one row per
link in `CrossSectionParams.coefficients`. GVS stores each link's profile
in `params.segments[i].link.cross_section_coefficients`.

## Continuum links

`ContinuumLinkParams` stores batched PCS parameters. `GVSLinkParams` stores
these quantities per segment, with a physical material or active generalized matrices:

| Field | Shape | Meaning |
|-------|-------|---------|
| `length` | `(N,)` | Link backbone lengths |
| `density` | `(N,)` | Volumetric mass densities |
| `reference_strain` | `(N, strain_dimension)` | Stress-free strain fields |
| `cross_section.coefficients` | `(N, max_coefficients)` | Packed geometry profiles |
| `stiffness` | `(N, generalized_dimension, generalized_dimension)` | Generalized link stiffness |
| `damping` | same as `stiffness` | Generalized link damping |
| `sectional_inertia` | `(N, d, d)` or `(N, Q, d, d)`, optional | Angular-first inertia per reference length |
| `sectional_inertia_mask` | `(N,)`, optional boolean | Select supplied sectional inertia per link. Other links use geometry and density. |
| `tip_inertia` | `(N, d, d)`, optional | Attached-body inertia about each link tip |

Stiffness and damping are finite symmetric matrices. They are not required to
be diagonal or positive definite, which permits anisotropic, coupled, fitted,
and learned constitutive models. Link lengths and densities must be finite and
strictly positive. Reference strains must also be finite.

The generalized dimension depends on the system:

| System | Canonical link matrix shape |
|--------|-----------------------------|
| Spatial PCS | `(N, 6, 6)` |
| PlanarPCS | `(N, 3, 3)` |
| GVS | `(N, max_dof, max_dof)` |

GVS matrices are zero-padded beyond each link's active basis coordinates.

## Distributed and attached-body inertia

Optional `sectional_inertia` and `tip_inertia` matrices describe mass and
rotational inertia in each link's local material frame, including an offset
center of mass. Use angular-first order with `d=3` for planar mechanics and
`d=6` for spatial mechanics. Sectional matrices are per unit reference length,
while tip matrices describe the whole attached body about the link tip. Omitting
sectional inertia uses geometry and density. Omitting tip inertia adds no attached
body. With supplied sectional matrices, `sectional_inertia_mask` selects which
links use them: `True` selects the override and `False` keeps geometry-and-density
evaluation. Omitting the mask selects every supplied row. This allows mixed
geometric and prepared inertia distributions, including subsequent density updates.

A sectional matrix may be constant along a link or sampled at its interior
Gauss nodes. Sampled arrays must match the model's quadrature grid, including
GVS padding. Matrices must be finite, symmetric, positive semidefinite, and
have an isotropic translational mass block.

`spatial_inertia` constructs these matrices from mass, center of mass, and
rotational inertia about that center, including parallel-axis and coupling terms:

```python
from soromox.systems import spatial_inertia

tip = spatial_inertia(masses, centers_of_mass, inertias_about_centers)
robot = robot.update_link_params(tip_inertia=tip)
```

Numeric updates preserve the model structure when shapes and optional-field
presence remain fixed. Allocate zero tip matrices before compilation if masses
will be attached later. See the helper's API reference below for input shapes
and units.

## Isotropic material model

`IsotropicMaterialParams` holds Young's modulus, either shear modulus or
Poisson's ratio, and optional scalar material damping. Each field may be a
scalar or one value per link.

```python
from soromox.systems import IsotropicMaterialParams

material = IsotropicMaterialParams(
    young_modulus=1.0e6,
    poisson_ratio=0.45,
    material_damping_coefficient=100.0,
)
```

Supply exactly one of `shear_modulus` and `poisson_ratio`. Moduli must be
positive, explicit Poisson ratios must lie in `(-1, 0.5)`, and damping must be
nonnegative. Omitting damping produces a zero damping matrix. The relation
\(G=E/[2(1+\nu)]\) is evaluated inside the material mapping so gradients
include both inputs. Changing which optional fields are present changes the
PyTree structure and requires recompilation.

### Rod constitutive laws

For solid GVS links, `RodConstitutiveLaw` lets you choose shear and torsion
independently. PCS and PlanarPCS use the defaults. For strain order
`[twist, bend_y, bend_z, extension, shear_y, shear_z]`, the local matrix is

\[
C=\mathrm{diag}(GJ,EI_y,EI_z,EA,GA_{s,y},GA_{s,z}).
\]

Area \(A\) and bending moments \(I_y,I_z\) subtract the cavity contribution
exactly. The model choices determine the effective shear areas \(A_s\) and
torsion constant \(J\). Rotational mass inertia uses \(I_y+I_z\), which can
differ from \(J\).

| Model | Default for solids | Required for tubes, optional for solids |
|---|---|---|
| `TransverseShearRodModel` | `UNIFORM` uses the full area \(A\). | `EFFECTIVE_AREA` accounts for nonuniform shear stress. |
| `TorsionRodModel` | `POLAR_MOMENT` uses \(J=I_y+I_z\). | `SAINT_VENANT` allows the section to warp freely. |

Effective shear matters most for short, thick links under transverse loads.
Circles and ellipses use Cowper shear factors that depend on Poisson's ratio.
For an ellipse, the two directions can have different factors. Rectangles
use Jourawski shear stresses, giving \(A_s=5A/6\) for a solid rectangle.

Saint-Venant torsion is exact for circles, annuli and solid ellipses.
Rectangles use Marshall's approximation. For hollow ellipses, both shear
and torsion are numerical approximations. Accuracy can decrease for very
eccentric cavities close to the outer boundary. See the
[transverse shear][soromox.systems.components.TransverseShearRodModel] and
[torsion][soromox.systems.components.TorsionRodModel] references for formulas
and limits. Rebuild the model to change the selected laws.

The scalar Kelvin–Voigt damping convention uses
\(V=\eta\,\mathrm{diag}(J,3I_y,3I_z,3A,A_{s,y},A_{s,z})\), including the
selected shear and torsion models. Cowper shear uses the elastic Poisson ratio
for both stiffness and damping. With explicit stiffness and Cowper shear,
supply an explicit damping matrix or leave damping disabled.

### Applying and updating material

Pass `IsotropicMaterial` or `SectionalLinearMaterial` to `LinkSpec` through
`material=`. A sectional law uses the six strain components above.
PlanarPCS selects `(kappa_z, sigma_x, sigma_y)`.

Use `robot.with_isotropic_material(material)` to apply the material to all
links. For PCS, PlanarPCS and GVS with a fixed basis,
`robot.link_matrices_from_material(material)` also returns the generalized
stiffness and damping matrices without changing the robot.

GVS retains the material in `params.segments[i].link.material`. Changing
a link's dimensions with [`with_params`](gvs/gvs.md#immutable-updates)
refreshes the stiffness and damping derived from that material. Explicit
generalized matrices remain independent inputs.

PCS and PlanarPCS store the projected matrices. To make them reflect a new
geometry, reapply the material after updating the dimensions.

```python
pcs = pcs.update_link_params(cross_section=new_section)
pcs = pcs.with_isotropic_material(material)
```

For complete examples, see [Parameters and Optimization](../../user-guide/parameters-and-optimization.md).

## Joints

GVS segments may start with a fixed, revolute, prismatic, helical,
cylindrical, planar, spherical, or free joint. `JointSpec` accepts stiffness
and damping in active joint coordinates. Omitted values create zero matrices.

At runtime, `JointParams` stores both matrices with the same GVS padding as the
link matrices:

```python
import jax.numpy as jnp

from soromox.systems import JointSpec

joint = JointSpec.revolute(
    axis="z",
    stiffness=jnp.array([[0.3]]),
    damping=jnp.array([[0.02]]),
)
```

The GVS global matrices interleave joint and link contributions before
projection into active coordinates. PCS has no separate joint component.

## Construction specs, params, and structure

The three object categories have different lifetimes:

| Category | Purpose | Typical examples |
|----------|---------|------------------|
| Specs | Convenient user input during construction | `LinkSpec`, `JointSpec`, `GVSSegment`, `FixedBasisStrainParameterization` |
| Params | Dynamic numeric JAX PyTrees | `ContinuumLinkParams`, `JointParams`, `PCSParams`, `GVSParams` |
| Structure | Static choices affecting layout or compilation | `PCSStructure`, `GVSStructure` |

Changing numeric params with the same layout supports JAX transformations.
Changes to segment count, basis order, active strains, or padding require
reconstruction with a new structure.

## API reference

::: soromox.systems.components
    options:
      show_root_heading: true
      show_source: false
      heading_level: 3
      group_by_category: true
      docstring_section_style: table
      members_order: source
