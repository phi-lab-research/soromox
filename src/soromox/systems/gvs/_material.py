"""Physical sectional operators and configuration-independent projections."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from soromox.systems.components.cross_sections import evaluate_section_dimensions
from soromox.systems.components.materials import (
    SectionalLinearMaterial,
    sectional_material_operators,
)
from soromox.utils.integration import gauss_quadrature

from .strain_parameterization import FixedBasisStrainParameterization
from .structures import GVSLinkStructure


def section_dimensions_at_points(
    coefficients: Array, structure: GVSLinkStructure, points: Array
) -> tuple[Array, Array | None]:
    """Evaluate outer and optional cavity dimensions from a GVS link layout.

    Args:
        coefficients: Packed cross-section profile coefficients.
        structure: Static model structure against which the parameters are resolved or
            validated.
        points: Normalized reference-link sampling abscissae.

    Returns:
        Outer and optional inner dimensions at all requested normalized points.
    """
    return evaluate_section_dimensions(
        structure.cross_section_geometry,
        coefficients,
        structure.cross_section_profile_types,
        structure.cross_section_profile_parameter_counts,
        points,
        hollow=structure.hollow,
    )


def sectional_operators(link, layout, points, *, compact=False):
    """Physical elastic/viscous operators at normalized reference abscissae.

    Args:
        compact: Store only the diagonal entries of an isotropic law.
        link: Physical link parameters including reference strain, section, and
            material.
        layout: Static segment or link structure used to interpret physical parameters.
        points: Normalized reference-link sampling abscissae.

    Returns:
        Physical strain operators with shape ``(points, 6, 6)``, or
        ``(points, 6, 1)`` for compact isotropic diagonals.
    """
    outer, inner = section_dimensions_at_points(
        link.cross_section_coefficients, layout, points
    )
    return sectional_material_operators(
        link.material,
        layout.cross_section_geometry,
        outer,
        inner,
        layout.constitutive_law,
        compact=compact,
    )


@eqx.filter_jit
def prepare_sectional_operators(params, structure, points):
    """Sample physical matrices once per interior Gauss point for both backends.

    Args:
        params: Canonical segment parameters.
        structure: Static segment layouts and quadrature counts.
        points: Interior nodes padded to the longest quadrature rule.

    Returns:
        Elastic and viscous arrays of shape (segments, points, 6, 1) for
        diagonal laws, or (segments, points, 6, 6) if any link uses a dense law.
        Explicit generalized matrices and unused slots contribute zeros.
    """
    compact = not any(
        isinstance(segment.link.material, SectionalLinearMaterial)
        for segment in params.segments
    )
    shape = (points.shape[1], 6, 1 if compact else 6)
    rows = []
    for i, (segment, layout) in enumerate(
        zip(params.segments, structure.segments, strict=True)
    ):
        count = layout.num_gauss_points
        if segment.link.material is None:
            rows.append((jnp.zeros(shape, dtype=points.dtype),) * 2)
            continue
        operators = sectional_operators(
            segment.link, layout.link, points[i, :count], compact=compact
        )
        padding = ((0, points.shape[1] - count), (0, 0), (0, 0))
        rows.append(tuple(jnp.pad(operator, padding) for operator in operators))
    return tuple(jnp.stack(values) for values in zip(*rows, strict=True))


@eqx.filter_jit
def projected_matrices(segment, layout, scale_angular):
    """Prepare constant matrices only where the field is a fixed basis.

    Args:
        segment: Segment index or resolved segment parameters for this operation.
        layout: Static segment or link structure used to interpret physical parameters.
        scale_angular: Whether angular basis rows are divided by physical link length.

    Returns:
        Constant generalized stiffness and damping for a fixed basis; zero placeholders
        for configuration-dependent fields.
    """
    field = segment.strain_parameterization
    if type(field) is not FixedBasisStrainParameterization:
        zero = jnp.zeros(
            (field.num_coordinates, field.num_coordinates),
            dtype=segment.link.length.dtype,
        )
        return zero, zero
    points, weights, _ = gauss_quadrature(layout.num_gauss_points)
    basis = jax.vmap(field.basis)(points)
    if scale_angular:
        basis = basis.at[:, :3, :].divide(segment.link.length)
    operators = sectional_operators(segment.link, layout.link, points)
    return tuple(
        segment.link.length
        * jnp.einsum("p,pai,pab,pbj->ij", weights, basis, operator, basis)
        for operator in operators
    )
