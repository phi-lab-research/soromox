"""Physical sectional operators and configuration-independent projections."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from soromox.systems.components.cross_sections import evaluate_section_dimensions
from soromox.systems.components.materials import sectional_material_operators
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


def sectional_operators(link, layout, points):
    """Physical elastic/viscous operators at normalized reference abscissae.

    Args:
        link: Physical link parameters including reference strain, section, and
            material.
        layout: Static segment or link structure used to interpret physical parameters.
        points: Normalized reference-link sampling abscissae.

    Returns:
        Elastic and viscous physical strain operators, each shape ``(points, 6, 6)``.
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
    )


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
