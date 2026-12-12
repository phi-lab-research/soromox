"""Construction and material projection for GVS segment specifications."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import numpy as np
from jax import Array, vmap
from jax import numpy as jnp

from soromox.systems.components import (
    ContinuumLinkParams,
    CrossSectionGeometry,
    CrossSectionParams,
    IsotropicMaterial,
    JointParams,
    section_properties,
)
from soromox.systems.gvs.params import GVSParams, _PackedGVSParams
from soromox.systems.gvs.primitives import Joint
from soromox.systems.gvs.specs import GVSSegment
from soromox.systems.gvs.strain_parameterization._layout import (
    coordinate_order,
    parameterization_layout,
)
from soromox.systems.gvs.strain_parameterization.fixed_basis import (
    _BASIS_FUNCTIONS,
    FixedBasisStrainParameterization,
)
from soromox.systems.gvs.structures import (
    GVSJointStructure,
    GVSLinkStructure,
    GVSSegmentStructure,
    GVSStrainBasisStructure,
    GVSStructure,
)
from soromox.utils.integration import gauss_quadrature

from ._material import section_dimensions_at_points

__all__ = [
    "material_operators_from_params",
    "params_and_structure_from_segments",
    "project_sectional_matrices",
]


def _link_dof(segment: GVSSegmentStructure) -> int:
    """Number of active strain coordinates for this segment.

    Args:
        segment: Segment index or resolved segment parameters for this operation.

    Returns:
        Number of active strain coordinates for this segment.
    """
    return segment.link_dof


def _resolve_structure(
    params: GVSParams | _PackedGVSParams, structure: GVSStructure
) -> GVSStructure:
    """Return a fully resolved GVS structure compatible with ``params``.

    Args:
        params: Typed physical parameters with the existing coordinate and segment
            layout.
        structure: Static model structure against which the parameters are resolved or
            validated.

    Returns:
        Resolved static GVS structure with explicit padding sizes.
    """
    if isinstance(params, GVSParams):
        params.validate_for_update_against_structure(structure)
        params = params._pack(structure)
    params.validate_for_update_against_structure(structure)
    max_dof = (
        int(params.link.stiffness.shape[-1])
        if structure.max_dof is None
        else int(structure.max_dof)
    )
    max_num_gauss_points = (
        max(segment.num_gauss_points for segment in structure.segments)
        if structure.max_num_gauss_points is None
        else int(structure.max_num_gauss_points)
    )
    return GVSStructure(
        segments=structure.segments,
        max_dof=max_dof,
        max_num_gauss_points=max_num_gauss_points,
        scale_rotational_basis_by_length=(structure.scale_rotational_basis_by_length),
    )


@eqx.filter_jit
def _strain_basis_at_points(
    basis: GVSStrainBasisStructure | None, points: Array, max_dof: int
) -> Array:
    """Evaluate a strain-basis specification at normalized material coordinates.

    Reuse compiled evaluation across numeric model changes.

    Args:
        basis: Static basis family, strain selector, and polynomial orders.
        points: Normalized material coordinates, shape ``(point_count,)``.
        max_dof: Static padded number of basis columns.

    Returns:
        Basis matrices of shape ``(point_count, 6, max_dof)``. Coordinates
        remain dynamic, so transformed calls can differentiate them.
    """
    if basis is None:
        return jnp.zeros((points.size, 6, max_dof), dtype=points.dtype)
    function = _BASIS_FUNCTIONS[basis.type]
    selector = jnp.asarray(basis.strain_selector)
    order = jnp.asarray(basis.basis_order)
    return vmap(lambda point: function(point, selector, order, max_dof))(points)


def section_properties_at_points(
    coefficients: Array, structure: GVSLinkStructure, points: Array
) -> tuple[Array, Array, Array, Array]:
    """Evaluate area moments and area for GVS mass assembly.

    Args:
        coefficients: Packed cross-section profile coefficients for one link.
        structure: Static link geometry and profile layout.
        points: Normalized arc-length positions, shape (point_count,).

    Returns:
        Tuple (Ix, Iy, Iz, area) with one value per point. Moments are in metres to the
        fourth power and areas in square metres.
    """
    outer, inner = section_dimensions_at_points(coefficients, structure, points)
    return section_properties(structure.cross_section_geometry, outer, inner)


def project_sectional_matrices(
    params: GVSParams | _PackedGVSParams,
    structure: GVSStructure,
    sectional_matrix: Callable[[int, Array], Array],
) -> Array:
    """Integrate a sectional constitutive law through the configured GVS bases.

    Args:
        params: Canonical GVS parameters, including lengths and padded size.
        structure: Static basis and quadrature choices.
        sectional_matrix: Function of link index and physical arc positions
            within that link, returning shape ``(points, 6, 6)``.

    Returns:
        Generalized matrices with shape ``(links, max_dof, max_dof)``, using
        GVS's Gauss rule and rotational length scaling. Numeric inputs may
        be JAX tracers.
    """
    if isinstance(params, GVSParams):
        params.validate_for_update_against_structure(structure)
        params = params._pack(structure)
    params.validate_for_update_against_structure(structure)
    if any(segment.basis is None for segment in structure.segments):
        raise NotImplementedError(
            "Fixed material projections require FixedBasisStrainParameterization; use elastic_force_derivative_q(q)."
        )
    matrices = []
    max_dof = params.link.stiffness.shape[-1]
    for index, segment in enumerate(structure.segments):
        points, weights, _ = gauss_quadrature(segment.num_gauss_points)
        length = params.link.length[index]
        basis = _strain_basis_at_points(segment.basis, points, max_dof)
        if structure.scale_rotational_basis_by_length:
            basis = basis.at[:, :3, :].divide(length)
        local = sectional_matrix(index, length * points)
        if local.shape != (points.size, 6, 6):
            raise ValueError("sectional_matrix must return shape (points, 6, 6).")
        matrices.append(
            length * jnp.einsum("p,pai,pab,pbj->ij", weights, basis, local, basis)
        )
    return jnp.stack(matrices)


def material_operators_from_params(
    params: GVSParams | _PackedGVSParams,
    structure: GVSStructure,
    *,
    poisson_ratios: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Build unit-response material operators for all GVS links.

    The returned arrays project cross-section mechanics through each link's
    configured strain basis and Gauss quadrature rule. They satisfy
    ``K = E * K_E + G * K_G`` and ``D = eta * D_eta`` when the per-link
    material scalars are broadcast over the final two axes, at the supplied
    Poisson ratios. Cowper shear therefore requires rebuilding these operators
    when the elastic material changes.

    Args:
        params: Canonical GVS parameters providing link lengths and packed
            cross-section coefficients.
        structure: Static GVS layout providing cross-section geometries,
            profile metadata, bases, quadrature rules, and the padded DOF size.
        poisson_ratios: Optional per-link elastic Poisson ratios for Cowper
            shear. Omission builds reference operators at zero Poisson ratio.

    Returns:
        A tuple ``(young_operators, shear_operators, damping_operators)``. Each
        array has shape ``(num_segments, max_dof, max_dof)`` and represents the
        response to a unit Young's modulus, shear modulus, or material damping
        coefficient, respectively.

    Raises:
        ValueError: If the parameters or structure contain incompatible profile
            coefficients, unsupported cross-section data, invalid quadrature
            configuration, or invalid Poisson ratios for Cowper shear.
    """
    if any(segment.basis is None for segment in structure.segments):
        raise NotImplementedError(
            "Fixed material projections require FixedBasisStrainParameterization; use elastic_force_derivative_q(q)."
        )
    return _prepare_material_operators(params, structure, poisson_ratios=poisson_ratios)


def _prepare_material_operators(
    params: GVSParams | _PackedGVSParams,
    structure: GVSStructure,
    *,
    poisson_ratios: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Prepare linear operators and zero placeholders for general kinematics.

    General fields have no constant material projection. Their placeholder
    matrices must never be consumed by mechanics; public mechanics entry points
    reject those models until configuration-dependent projection is available.

    Args:
        params: Typed physical parameters with the existing coordinate and segment
            layout.
        structure: Static model structure against which the parameters are resolved or
            validated.
        poisson_ratios: Optional per-link Poisson ratios used by constitutive shear
            corrections.

    Returns:
        Prepared Young, shear, and damping unit-response matrices per link.
    """
    if isinstance(params, GVSParams):
        params.validate_for_update_against_structure(structure)
        params = params._pack(structure)
    params.validate_for_update_against_structure(structure)
    max_dof = (
        int(params.link.stiffness.shape[-1])
        if structure.max_dof is None
        else int(structure.max_dof)
    )
    # Validate before JIT turns even eager material inputs into tracers.
    if poisson_ratios is not None:
        for index, segment in enumerate(structure.segments):
            law = segment.link.constitutive_law
            geometry = segment.link.cross_section_geometry
            if law.requires_poisson_ratio(geometry):
                law.validate_poisson_ratio(geometry, poisson_ratios[index])
    # Check numerical section results before material projection is traced.
    for index, segment in enumerate(structure.segments):
        link = segment.link
        if link.cross_section_geometry == CrossSectionGeometry.ELLIPTICAL:
            points, _, _ = gauss_quadrature(segment.num_gauss_points)
            points = jnp.concatenate((jnp.array([0.0, 1.0]), points))
            outer, inner = section_dimensions_at_points(
                params.link.cross_section.coefficients[index], link, points
            )
            link.constitutive_law.cross_section_properties(
                link.cross_section_geometry,
                outer,
                inner,
                poisson_ratio=0.0 if poisson_ratios is None else poisson_ratios[index],
            )
    operators = [
        _material_operators_for_link(
            segment.link,
            segment.basis,
            segment.num_gauss_points,
            max_dof,
            structure.scale_rotational_basis_by_length,
            params.link.length[index],
            params.link.cross_section.coefficients[index],
            jnp.zeros((), dtype=params.link.length.dtype)
            if poisson_ratios is None
            else poisson_ratios[index],
        )
        if segment.basis is not None
        else (jnp.zeros((max_dof, max_dof), dtype=params.link.length.dtype),) * 3
        for index, segment in enumerate(structure.segments)
    ]
    return tuple(jnp.stack(values) for values in zip(*operators, strict=True))


@eqx.filter_jit
def _material_operators_for_link(
    link_structure: GVSLinkStructure,
    basis_structure: GVSStrainBasisStructure,
    num_gauss_points: int,
    max_dof: int,
    scale_rotational_basis_by_length: bool,
    length: Array,
    coefficients: Array,
    poisson_ratio: Array,
) -> tuple[Array, Array, Array]:
    """Project one link's material responses with a reusable compiled computation.

    Args:
        link_structure: Static cross-section geometry and profile metadata.
        basis_structure: Static strain basis family, selectors, and orders.
        num_gauss_points: Number of interior Gauss-Legendre points.
        max_dof: Padded number of generalized coordinates for the link.
        scale_rotational_basis_by_length: Whether to normalize rotational basis rows.
        length: Physical link length in metres.
        coefficients: Packed cross-section profile coefficients for the link.
        poisson_ratio: Elastic Poisson ratio used for Cowper shear correction.

    Returns:
        Young, shear, and damping operators, each shaped ``(max_dof, max_dof)``.
    """
    points, weights, _ = gauss_quadrature(num_gauss_points)
    basis = _strain_basis_at_points(basis_structure, points, max_dof)
    if scale_rotational_basis_by_length:
        basis = basis.at[:, :3, :].divide(length)
    outer, inner = section_dimensions_at_points(coefficients, link_structure, points)
    diagonals = link_structure.constitutive_law.material_diagonals(
        link_structure.cross_section_geometry,
        outer,
        inner,
        poisson_ratio=poisson_ratio,
    )
    return tuple(
        length * jnp.einsum("p,pri,pr,prj->ij", weights, basis, diagonal, basis)
        for diagonal in diagonals
    )


def _pad_matrix(value: Array | list, dof: int, max_dof: int, name: str) -> Array:
    """Pad a link matrix to the shared generalized-coordinate size.

    Args:
        value: Square matrix in active or already padded coordinates. An empty array
            denotes a zero matrix.
        dof: Number of active coordinates for this link.
        max_dof: Shared padded matrix dimension.
        name: Matrix name used in shape-validation errors.

    Returns:
        A JAX array of shape (max_dof, max_dof) with zero padding.

    Raises:
        ValueError: If the input matrix has neither the active nor padded shape.
    """
    matrix = jnp.asarray(value)
    if matrix.size == 0:
        return jnp.zeros((max_dof, max_dof))
    if matrix.shape == (max_dof, max_dof):
        return matrix
    if matrix.shape != (dof, dof):
        raise ValueError(
            f"{name} must have shape ({dof}, {dof}) or "
            f"({max_dof}, {max_dof}), got {matrix.shape}."
        )
    return jnp.pad(matrix, ((0, max_dof - dof), (0, max_dof - dof)))


def params_and_structure_from_segments(
    segments: list[GVSSegment] | tuple[GVSSegment, ...],
    *,
    gravity: Array | None = None,
    max_dof: int | None = None,
    max_num_gauss_points: int | None = None,
    scale_rotational_basis_by_length: bool = False,
) -> tuple[GVSParams, GVSStructure]:
    """Convert segment specifications to canonical params and static structure.

    Link and joint matrices expressed in active coordinates are zero-padded to
    the common ``max_dof`` size. Isotropic link material properties are first
    projected through the configured strain bases; explicit link matrices pass
    through unchanged apart from padding.

    Args:
        segments: Non-empty sequence of segment construction specifications.
        gravity: Optional world-frame gravity vector with shape ``(3,)``.
            Defaults to ``[0, 0, 9.81]``.
        max_dof: Optional common padded generalized-coordinate dimension. When
            omitted, the largest joint or link DOF among the segments is used.
        max_num_gauss_points: Optional common quadrature padding size. When
            omitted, the largest segment quadrature rule is used.
        scale_rotational_basis_by_length: Whether rotational strain-basis rows
            are divided by the associated link length during projection.

    Returns:
        A tuple ``(params, structure)`` containing validated canonical
        :class:`GVSParams` and the corresponding static :class:`GVSStructure`.

    Raises:
        KeyError: If a joint or basis type is unsupported.
        ValueError: If ``segments`` is empty; a quadrature rule has fewer than
            five points; an explicit matrix has an invalid shape; a material
            source is incomplete; or either padding size is too small.
    """
    if not segments:
        raise ValueError("GVS requires at least one segment.")
    input_segments = tuple(segments)
    joint_dofs = [Joint.DICT_JOINT_TYPE_DOF[s.joint.type] for s in input_segments]

    static_segments = tuple(
        GVSSegmentStructure(
            link=GVSLinkStructure(
                cross_section_geometry=segment.link.cross_section_geometry,
                hollow=segment.link.hollow,
                constitutive_law=segment.link.constitutive_law,
                cross_section_profile_types=segment.link.cross_section_profile_types,
                cross_section_profile_parameter_counts=(
                    segment.link.cross_section_profile_parameter_counts
                ),
            ),
            joint=GVSJointStructure(
                type=segment.joint.type,
                axis=segment.joint.axis,
                plane=segment.joint.plane,
                pitch=float(segment.joint.pitch),
            ),
            basis=(
                GVSStrainBasisStructure(
                    type=segment.strain_parameterization.family,
                    strain_selector=segment.strain_parameterization.strain_selector,
                    basis_order=segment.strain_parameterization.basis_order,
                )
                if type(segment.strain_parameterization)
                is FixedBasisStrainParameterization
                else None
            ),
            num_link_coordinates=segment.strain_parameterization.num_coordinates,
            parameterization_layout=parameterization_layout(
                segment.strain_parameterization
            ),
            num_gauss_points=int(segment.num_gauss_points),
        )
        for segment in input_segments
    )
    link_dofs = [_link_dof(segment) for segment in static_segments]
    required_max_dof = max(joint_dofs + link_dofs)
    layout_max_dof = required_max_dof if max_dof is None else max_dof
    if layout_max_dof < required_max_dof:
        raise ValueError(
            f"max_dof={layout_max_dof} is smaller than required DOF {required_max_dof}."
        )
    required_max_num_gauss_points = max(
        segment.num_gauss_points for segment in static_segments
    )
    if any(segment.num_gauss_points < 5 for segment in static_segments):
        raise ValueError("Every GVS segment requires at least 5 Gauss points.")
    layout_max_num_gauss_points = (
        required_max_num_gauss_points
        if max_num_gauss_points is None
        else max_num_gauss_points
    )
    if layout_max_num_gauss_points < required_max_num_gauss_points:
        raise ValueError(
            "max_num_gauss_points must cover every segment quadrature rule."
        )
    structure = GVSStructure(
        segments=static_segments,
        max_dof=layout_max_dof,
        max_num_gauss_points=layout_max_num_gauss_points,
        scale_rotational_basis_by_length=scale_rotational_basis_by_length,
    )

    max_coefficients = max(
        len(segment.link.cross_section_coefficients) for segment in input_segments
    )
    coefficients = jnp.zeros((len(input_segments), max_coefficients))
    for index, segment in enumerate(input_segments):
        values = jnp.asarray(segment.link.cross_section_coefficients)
        coefficients = coefficients.at[index, : values.size].set(values)

    zeros = jnp.zeros((len(input_segments), layout_max_dof, layout_max_dof))
    joint_stiffness = []
    joint_damping = []
    for index, segment in enumerate(input_segments):
        joint_stiffness.append(
            _pad_matrix(
                segment.joint.stiffness,
                joint_dofs[index],
                layout_max_dof,
                "joint stiffness",
            )
        )
        joint_damping.append(
            _pad_matrix(
                segment.joint.damping,
                joint_dofs[index],
                layout_max_dof,
                "joint damping",
            )
        )
    params = _PackedGVSParams(
        gravity=gravity,
        link=ContinuumLinkParams(
            length=jnp.asarray([segment.link.length for segment in input_segments]),
            density=jnp.asarray([segment.link.density for segment in input_segments]),
            reference_strain=jnp.asarray(
                [segment.link.reference_strain for segment in input_segments],
                dtype=float,
            ),
            cross_section=CrossSectionParams(coefficients=coefficients),
            stiffness=zeros,
            damping=zeros,
        ),
        joint=JointParams(
            stiffness=jnp.stack(joint_stiffness),
            damping=jnp.stack(joint_damping),
        ),
    )
    poisson_ratios = []
    for segment in input_segments:
        link = segment.link
        if link.young_modulus is not None:
            nu = link.young_modulus / (2 * link._resolved_shear_modulus()) - 1
        else:
            if (
                link.constitutive_law.requires_poisson_ratio(
                    link.cross_section_geometry
                )
                and link.material_damping_coefficient is not None
            ):
                raise ValueError(
                    "Cowper material damping requires elastic moduli; provide an explicit damping matrix when stiffness is explicit."
                )
            nu = 0.0  # Unused when both matrices are explicit or damping is disabled.
        poisson_ratios.append(nu)
    young_operator, shear_operator, damping_operator = _prepare_material_operators(
        params, structure, poisson_ratios=jnp.asarray(poisson_ratios)
    )
    link_stiffness = []
    link_damping = []
    for index, segment in enumerate(input_segments):
        link_dof = link_dofs[index]
        if segment.link.material is not None:
            stiffness = jnp.zeros((layout_max_dof, layout_max_dof))
        elif segment.link.stiffness is None:
            stiffness = (
                segment.link.young_modulus * young_operator[index]
                + segment.link._resolved_shear_modulus() * shear_operator[index]
            )
        else:
            stiffness = _pad_matrix(
                segment.link.stiffness, link_dof, layout_max_dof, "link stiffness"
            )
        if segment.link.damping is not None:
            damping = _pad_matrix(
                segment.link.damping, link_dof, layout_max_dof, "link damping"
            )
        elif segment.link.material_damping_coefficient is not None:
            damping = (
                segment.link.material_damping_coefficient * damping_operator[index]
            )
        else:
            damping = jnp.zeros_like(damping_operator[index])
        # Explicit matrices use the public component order; kernels use canonical rows.
        inverse = jnp.asarray(
            np.argsort(coordinate_order(segment.strain_parameterization)),
            dtype=jnp.int32,
        )
        permutation = jnp.concatenate([inverse, jnp.arange(link_dof, layout_max_dof)])
        if segment.link.stiffness is not None:
            stiffness = stiffness[permutation[:, None], permutation[None, :]]
        if segment.link.damping is not None:
            damping = damping[permutation[:, None], permutation[None, :]]
        link_stiffness.append(stiffness)
        link_damping.append(damping)
    params = params.replace(
        link=params.link.replace(
            stiffness=jnp.stack(link_stiffness), damping=jnp.stack(link_damping)
        )
    )
    params.validate_against_structure(structure)
    grouped = GVSParams._unpack(
        params,
        tuple(segment.strain_parameterization for segment in input_segments),
        tuple(joint_dofs),
        tuple(
            len(segment.link.cross_section_coefficients) for segment in input_segments
        ),
    )
    canonical = []
    for source, segment in zip(input_segments, grouped.segments, strict=True):
        material = source.link.material
        if (
            material is None
            and type(source.strain_parameterization)
            is not FixedBasisStrainParameterization
        ):
            if source.link.stiffness is not None or source.link.damping is not None:
                raise ValueError(
                    "General strain requires a material; move generalized matrices to coordinate-space passive elements."
                )
            material = IsotropicMaterial(
                young_modulus=source.link.young_modulus,
                shear_modulus=source.link.shear_modulus,
                poisson_ratio=source.link.poisson_ratio,
                material_damping_coefficient=source.link.material_damping_coefficient,
            )
        if material is not None:
            segment = segment.replace(
                link=segment.link.replace(
                    material=material, stiffness=None, damping=None
                )
            )
        canonical.append(segment)
    return grouped.replace(segments=tuple(canonical)), structure
