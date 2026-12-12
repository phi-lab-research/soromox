"""Physical sectional operators and configuration-independent projections."""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from soromox.systems.components.cross_sections import (
    CrossSectionGeometry,
    evaluate_section_dimensions,
)
from soromox.systems.components.materials import (
    IsotropicMaterial,
    SectionalLinearMaterial,
    sectional_material_operators,
)
from soromox.systems.params import _contains_tracer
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


# One worker runs the first half while the calling thread runs the second.
# Both use the same JAX CPU device and the same compiled executable.
_section_pool = ThreadPoolExecutor(max_workers=1)
_MIN_PARALLEL_POINTS = 4096


@jax.jit
def _split_points(points):
    """Preserve 128 point spline blocks and repeat a valid node for padding."""
    extra = -points.size % 256
    if extra:
        points = jnp.pad(points, (0, extra), mode="edge")
    return tuple(jnp.split(points, 2))


def _cpu_count():
    """Respect process affinity on systems that expose it."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def section_groups(structure, points):
    """Split long, varying hollow ellipses into contiguous CPU work units."""
    if (
        points.shape[1] - 2 < _MIN_PARALLEL_POINTS
        or isinstance(points, jax.core.Tracer)
        or jax.config.jax_disable_jit
        or len(points.devices()) != 1
        or next(iter(points.devices())).platform != "cpu"
        or _cpu_count() < 2
    ):
        return {}
    return {
        i: _split_points(points[i, 1 : layout.num_gauss_points + 1])
        for i, layout in enumerate(structure.segments)
        if layout.num_gauss_points >= _MIN_PARALLEL_POINTS
        and layout.link.cross_section_geometry == CrossSectionGeometry.ELLIPTICAL
        and layout.link.hollow
        and max(layout.link.cross_section_profile_parameter_counts) > 1
    }


_evaluate_group = jax.jit(sectional_operators, static_argnames=("layout", "compact"))


def _first_half(evaluate, nodes, x64, device):
    """Match the caller's thread-local JAX precision and device selection."""
    with jax.enable_x64(x64), jax.default_device(device):
        return evaluate(nodes)


def parallel_sections(params, structure, groups):
    """Dispatch concrete CPU designs and keep JAX transformations in one trace."""
    if (
        not groups
        or jax.config.jax_disable_jit
        or len(params.segments) != len(structure.segments)
        or _contains_tracer((params, groups))
        or any(
            isinstance(s.link.material, SectionalLinearMaterial)
            for s in params.segments
        )
    ):
        return {}

    chunks = {}
    for index, (left, right) in groups.items():
        link = params.segments[index].link
        if not isinstance(link.material, IsotropicMaterial):
            continue
        layout = structure.segments[index].link
        evaluate = partial(_evaluate_group, link, layout, compact=True)
        first = _section_pool.submit(
            _first_half,
            evaluate,
            left,
            jax.config.x64_enabled,
            jax.config.jax_default_device,
        )
        second = evaluate(right)
        chunks[index] = first.result(), second
    return chunks


@eqx.filter_jit
def prepare_sectional_operators(params, structure, points, chunks=None):
    """Sample physical matrices once per interior Gauss point for both backends.

    Args:
        params: Canonical segment parameters.
        structure: Static segment layouts and quadrature counts.
        points: Interior nodes padded to the longest quadrature rule.
        chunks: Optional precomputed operator pairs grouped by segment index.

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
        if chunks and i in chunks:
            operators = tuple(
                jnp.concatenate(parts)[:count] for parts in zip(*chunks[i], strict=True)
            )
        else:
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
