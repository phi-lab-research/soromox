# GVS strain parameterizations and migration

GVS now describes each link with a strain increment function and groups its
parameters by segment. `FixedBasisStrainParameterization` preserves the existing
fixed-basis model. `SigmoidStrainParameterization`,
`GaussianPulseStrainParameterization`, and `SumStrainParameterization` allow the
strain shape to depend on configuration. This change breaks direct `GVSParams` construction,
parameter-tree paths, positional segment construction, and code that assumes
every segment has a fixed basis.

`FixedBasisStrainParameterization` evaluates `B(s_normalized) @ q_link`.
The basis functions are independent of configuration and can have arbitrary
spatial dependence, including higher-order Legendre polynomials.

## Constructing segments

Previously, a segment specified a basis:

```python
segment = GVSSegment(
    joint=joint,
    link=link,
    basis=StrainBasisSpec(
        type="legendre", strain_selector=("kappa_y", "kappa_z"), basis_order=1,
    ),
    num_gauss_points=5,
)
```

The preferred interface names the executable parameterization explicitly:

```python
from soromox.systems import (
    GVS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
)

segment = GVSSegment(
    joint=JointSpec(type="fixed"),
    link=LinkSpec.circular(
        length=0.2, radius=0.02, density=1000.0,
        reference_strain=[0, 0, 0, 1, 0, 0],
        young_modulus=2000.0, shear_modulus=1000.0,
    ),
    strain_parameterization=FixedBasisStrainParameterization(
        family="legendre", components=("kappa_y", "kappa_z"), order=1,
    ),
    num_gauss_points=5,
)
robot = GVS.from_segments([segment], backend="jax")
```

`GVSSegment` arguments are now keyword-only. `basis=StrainBasisSpec(...)` remains
an adapter for existing fixed-basis models; provide exactly one of `basis` and
`strain_parameterization`. Legacy material keywords also remain valid for fixed-basis
models, so changing the basis spelling alone need not change material ownership.

`FixedBasisStrainParameterization.components` preserves the supplied component
order. To reuse an old state vector, list the active components in the old canonical order:
`kappa_x`, `kappa_y`, `kappa_z`, `sigma_x`, `sigma_y`, `sigma_z`. Its `order` is
either a scalar or one entry per selected component; the old six-component order
vector must be filtered to the selected components. For Fourier fields, order
`n` still contributes `2*n + 1` coordinates per component.
`FixedBasisStrainParameterization(family="gaussian", ...)` retains fixed centers and widths;
`GaussianPulseStrainParameterization` instead makes the width and center
configuration coordinates.

## Updating and differentiating parameters

`GVSParams` now owns `segments: tuple[GVSSegmentParams, ...]`. Each segment owns
`joint`, `link`, and `strain_parameterization`, in that order. Link length and
density are scalars; reference strain has shape `(6,)`. Cross-section coefficients
and any explicit coordinate matrices are unpadded.

| Previous path | Canonical path |
| --- | --- |
| `params.link.length[i]` | `params.segments[i].link.length` |
| `params.link.density[i]` | `params.segments[i].link.density` |
| `params.link.reference_strain[i]` | `params.segments[i].link.reference_strain` |
| `params.link.cross_section.coefficients[i, :n]` | `params.segments[i].link.cross_section_coefficients` |
| `params.joint.stiffness[i, :n, :n]` | `params.segments[i].joint.stiffness` |
| Explicit link stiffness/damping | `params.segments[i].link.stiffness` / `.damping` (unpadded, public coordinate order) |
| Fixed-basis metadata | `params.segments[i].strain_parameterization` |

Update a canonical leaf, then call `with_params` to rebuild derived data:

```python
import equinox as eqx

params = eqx.tree_at(
    lambda p: p.segments[0].link.density,
    robot.params,
    1.05 * robot.params.segments[0].link.density,
)
robot = robot.with_params(params)
```

Use the same paths inside JAX differentiation. `params.link` and `params.joint`
are computed compatibility views for legacy linear parameters, not PyTree leaves;
they cannot be targets of `eqx.tree_at`. Material-backed models require the
canonical paths. Code that directly constructs `GVSParams(link=..., joint=...)`
must construct segment parameter objects instead, or use `GVS.from_segments` and
update the resulting parameters. Existing serialized parameter trees and optimizer
states need an explicit conversion to the new layout.

Numeric updates preserve the field layout. Changing the field family, component
order, coordinate count, or composition requires rebuilding the model. Low-level
consumers should use `segment.link_dof`; `structure.segments[i].basis` is `None`
for a general parameterization.

## Configuration-dependent fields and physical materials

Use a canonical material for configuration-dependent mechanics:

```python
import jax.numpy as jnp
from soromox.systems import IsotropicMaterial, SigmoidStrainParameterization

segment = GVSSegment(
    joint=JointSpec(type="fixed"),
    link=LinkSpec.circular(
        length=0.2, radius=0.02, density=1000.0,
        reference_strain=[0, 0, 0, 1, 0, 0],
        material=IsotropicMaterial(
            young_modulus=2000.0, shear_modulus=1000.0,
            material_damping_coefficient=0.01,
        ),
    ),
    strain_parameterization=SigmoidStrainParameterization(components=("kappa_z",)),
    num_gauss_points=7,
)
robot = GVS.from_segments([segment], backend="jax")
q = jnp.array([0.2, 3.0, 0.4])  # amplitude, slope, normalized center
tip_pose = robot.forward_kinematics(q, robot.length)
```

The stored material law is linear in physical strain. Its projection into
configuration coordinates varies with `q`. `SectionalLinearMaterial(elastic=...,
viscous=...)` accepts dense physical `(6, 6)` operators. Do not supply `material`
together with the legacy moduli or generalized matrices. Material-backed links
store physical material leaves rather than constant generalized stiffness and
damping. Changing material stiffness does not require a passive element; update
`params.segments[i].link.material` and call `with_params(...)`. For example, for
the isotropic material above:

```python
params = eqx.tree_at(
    lambda p: p.segments[0].link.material.young_modulus,
    robot.params,
    1.2 * robot.params.segments[0].link.material.young_modulus,
)
robot = robot.with_params(params)
```

For `SectionalLinearMaterial`, update its `elastic` or `viscous` matrix in the same
way. Fixed-basis material projections are refreshed during rebuilding;
configuration-dependent models evaluate their changing projection at runtime.
`elastic_force_derivative_q(q)` returns the resulting tangent stiffness. It is
a derived quantity, not an independently editable force law.

Sigmoid coordinates are `(amplitude, slope, center)` per component; Gaussian
coordinates are `(amplitude, width, center)`. `SumStrainParameterization(a, b)`
concatenates the children's coordinates and adds their increments. Inspect `coordinate_names` on
the parameterization. Zero amplitudes or shape scales can make these coordinates
rank deficient; narrower features require adequate quadrature.

Public kinematics continues to use physical backbone coordinate `s`. The custom
field contract is `increment(s_normalized, q_link) -> (6,)`, with
`s_normalized` in `[0, 1]`; reference strain is added by GVS. The existing
`scale_rotational_basis_by_length` convention still applies to angular increments.

## Direct matrix updates and optional coordinate springs

Fixed-basis links configured with `LinkSpec(..., stiffness=K, damping=D)` continue
to support direct generalized matrix updates. This also applies to fixed-basis
links constructed with the legacy modulus keywords, whose stored parameters are
projected matrices. No `CoordinateImpedance` is required. Use the unpadded matrices
in the parameterization's public coordinate order:

```python
# fixed_robot is a fixed-basis model whose links have material=None.
params = eqx.tree_at(
    lambda p: (p.segments[0].link.stiffness, p.segments[0].link.damping),
    fixed_robot.params,
    (K_new, D_new),
)
fixed_robot = fixed_robot.with_params(params)
```

The bulk `fixed_robot.update_link_params(stiffness=..., damping=...)` API also
remains supported when all links use generalized matrices. Its arrays retain the
padded execution order of `fixed_robot.params.link`, so prefer the canonical paths
above for individual links. Update parameters and rebuild rather than editing the
derived `robot.K` or `robot.D` caches. Models with `link.material` use the material
update procedure above, including when their strain basis is fixed.

`CoordinateImpedance`, attached through `passive_elements=`, is an **optional
additional** spring/damper on selected internal coordinates. Its resisting force
is `K_c @ (q_selected - q_rest) + D_c @ qd_selected`. It is useful for a separate
coordinate spring, a nonzero rest configuration, or coupling across segments.
Its force and energy are added to the existing response; supplying the existing
robot stiffness again would double-count it.

For a fixed basis and zero rest configuration, adding coordinate stiffness is
equivalent to adding its selected matrix into the generalized stiffness matrix
(and likewise for damping). Use direct matrix updates when replacing an existing
identified fixed-basis stiffness/damping model. Configuration-dependent material
forces generally cannot be replaced by one constant generalized matrix.

## Backends and derivatives

Built-in fields and their sums support JAX and native Warp. Fixed-basis models
retain cached sparse basis evaluation. JAX supports custom
`StrainParameterization` subclasses; explicit Warp execution requires a native
adapter. Configuration-dependent straight-span relative kinematics currently
requires JAX.

The `inertia_solver` selection also applies to configuration-dependent strains.
`"auto"` uses spatial elimination for JAX CPU forward dynamics and a dense solve
on GPU or with explicit Warp. Use `robot.with_inertia_solver("spatial")` or
`robot.with_inertia_solver("dense")` to select the solve explicitly; spatial
elimination supports JAX on both CPU and GPU. This selection is independent of
`GVSBackendParams.jax_inertia_assembly`, which controls how JAX assembles dense
inertial terms. Both solver choices support the analytical derivative rules.

Ordinary dynamics evaluates built-in strain Jacobians, velocities, and acceleration
biases with explicit formulas, including composed fields. It contracts strain
curvature with `qd_link` directly, without constructing a Hessian or a
Jacobian-rate matrix. This does not require enabling analytical gradient rules.
Custom JAX fields retain a local AD fallback for these quantities.

JAX transformations of dynamics outputs use ordinary AD by default. Enable the
existing analytical rules with `custom_jvp_mode(True)` before tracing. Native Warp directional
kinematics and `wp.Tape` recordings are separate APIs; JAX transformations of
Warp-backed models use the analytical/JAX reference boundary. See
[Differentiation](differentiation.md) and the
[native Warp API](../api/execution/warp/gvs.md).
