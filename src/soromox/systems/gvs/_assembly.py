__all__ = ["assign_gvs_runtime_arrays"]

from typing import Any

import jax
import jax.numpy as jnp

from soromox.systems.gvs.params import GVSParams
from soromox.systems.gvs.primitives import Basis, Joint
from soromox.systems.gvs.strain_parameterization._layout import coordinate_order
from soromox.systems.gvs.structures import GVSSegmentStructure, GVSStructure
from soromox.systems.params import validate_quaternion_base_pose
from soromox.utils.dof import build_active_dof_basis
from soromox.utils.geometry import poses


def _set_model_field(model: Any, name: str, value: Any) -> None:
    object.__setattr__(model, name, value)


def _profile_endpoint_pairs(segment, coefficients):
    pairs = []
    start = 0
    for profile_type, count in zip(
        segment.link.cross_section_profile_types,
        segment.link.cross_section_profile_parameter_counts,
        strict=True,
    ):
        values = coefficients[start : start + count]
        pairs.append(
            (values[0], values[0])
            if profile_type == "constant"
            else (values[0], values[1])
        )
        start += count
    return pairs


def _validate_segments(
    segments: list[GVSSegmentStructure] | tuple[GVSSegmentStructure, ...],
    params: GVSParams,
    max_dof: int | None,
    max_num_gauss_points: int | None,
) -> None:
    params.validate_against_structure(
        GVSStructure(
            segments=tuple(segments),
            max_dof=max_dof,
            max_num_gauss_points=max_num_gauss_points,
        )
    )


def assign_gvs_runtime_arrays(
    model: Any,
    *,
    segments: list[GVSSegmentStructure] | tuple[GVSSegmentStructure, ...],
    params: GVSParams,
    max_dof: int | None,
    max_num_gauss_points: int | None,
    g: list[float] | jnp.ndarray,
    p0: jnp.ndarray | None,
) -> None:
    """Assemble padded runtime arrays from public GVS segment specs.

    Args:
        model: GVS instance receiving the assembled arrays during construction.
        segments: Static joint, link, basis, and quadrature specifications.
        params: Canonical physical parameters for those segments.
        max_dof: Common padded joint/link width, or None to infer the maximum.
        max_num_gauss_points: Common quadrature padding, or None to infer it.
        g: World-frame gravitational acceleration with shape ``(3,)``.
        p0: Base quaternion and translation with shape ``(7,)``, or None for
            the identity pose.

    Returns:
        None. Runtime fields are assigned to ``model``.
    """
    _validate_segments(segments, params, max_dof, max_num_gauss_points)

    _set_model_field(model, "num_segments", len(segments))
    num_gauss_points_per_segment = [segment.num_gauss_points for segment in segments]
    _set_model_field(
        model,
        "num_gauss_points",
        jnp.asarray(num_gauss_points_per_segment, dtype=jnp.int32),
    )

    if max_num_gauss_points is None:
        max_num_gauss_points = max(num_gauss_points_per_segment)
    elif max_num_gauss_points < max(num_gauss_points_per_segment):
        raise ValueError(
            "max_num_gauss_points must be greater than or equal to the maximum "
            f"segment num_gauss_points ({max(num_gauss_points_per_segment)}), "
            f"but got {max_num_gauss_points}."
        )
    if max_num_gauss_points < 5:
        raise ValueError(
            f"max_num_gauss_points must be at least 5, got {max_num_gauss_points}."
        )

    _set_model_field(model, "max_num_gauss_points", max_num_gauss_points)
    _set_model_field(model, "max_num_integration_points", max_num_gauss_points + 2)

    dofs_joint = [Joint.DICT_JOINT_TYPE_DOF[s.joint.type] for s in segments]
    dofs_link = [s.link_dof for s in segments]
    real_max_dof = max(dofs_joint + dofs_link)

    if max_dof is None:
        max_dof = real_max_dof
    elif max_dof < real_max_dof:
        raise ValueError(
            "max_dof must be greater than or equal to the maximum DOF in links "
            f"and joints ({real_max_dof}), but got {max_dof}."
        )
    _set_model_field(model, "max_dof", max_dof)

    n_segments = model.num_segments
    max_num_integration_points = model.max_num_integration_points

    segment_rows = []
    section_profiles = []

    for i_segment, segment in enumerate(segments):
        joint_dof = Joint.DICT_JOINT_TYPE_DOF[segment.joint.type]
        pairs = _profile_endpoint_pairs(
            segment, params.link.cross_section.coefficients[i_segment]
        )
        zero_pair = (jnp.array(0.0), jnp.array(0.0))
        geometry = int(segment.link.cross_section_geometry)
        radius_pair = pairs[0] if geometry == 0 else zero_pair
        rectangular_pairs = pairs[:2] if geometry == 1 else [zero_pair, zero_pair]
        elliptical_pairs = pairs[:2] if geometry == 2 else [zero_pair, zero_pair]
        segment_data = model._build_segment_i(
            joint_structure=segment.joint,
            link_structure=segment.link,
            basis_structure=segment.basis,
            link_dof=segment.link_dof,
            length=params.link.length[i_segment],
            density=params.link.density[i_segment],
            cross_section_coefficients=params.link.cross_section.coefficients[
                i_segment
            ],
            reference_strain=params.link.reference_strain[i_segment],
            joint_stiffness=params.joint.stiffness[i_segment, :joint_dof, :joint_dof],
            num_gauss_points=segment.num_gauss_points,
            max_dof=max_dof,
            max_num_integration_points=max_num_integration_points,
            z1=model.Z1,
            z2=model.Z2,
        )

        segment_rows.append(segment_data)
        section_profiles.append((radius_pair, *rectangular_pairs, *elliptical_pairs))

    # Each segment is already padded. Stack its completed arrays once instead
    # of allocating and scattering every row of every runtime array.
    stacked = jax.tree.map(lambda *rows: jnp.stack(rows), *segment_rows)
    segment_lengths = stacked.L.astype(float)
    dofs_per_segment = stacked.dofs_joint_link.astype(int)
    strain_selector = stacked.strain_selector.astype(bool)
    _set_model_field(model, "segment_lengths", segment_lengths)
    _set_model_field(model, "dofs_per_segment", dofs_per_segment)
    for name in (
        "num_integration_points",
        "integration_points",
        "integration_weights",
        "mass_diagonals",
        "B_joint",
        "B_Xs",
        "B_Z1",
        "B_Z2",
        "xi_ref_joint",
        "xi_ref_Xs",
        "xi_ref_Z1",
        "xi_ref_Z2",
        "joint_stiffness",
    ):
        dtype = int if name == "num_integration_points" else float
        _set_model_field(model, name, getattr(stacked, name).astype(dtype))
    _set_model_field(
        model,
        "basis_type_index",
        jnp.asarray(
            [
                Basis.BASISTYPE_MAP[s.basis.type] if s.basis is not None else -1
                for s in segments
            ],
            dtype=int,
        ),
    )
    _set_model_field(
        model,
        "basis_active_params",
        jnp.asarray(
            [
                s.basis.strain_selector if s.basis is not None else (0,) * 6
                for s in segments
            ],
            dtype=float,
        ),
    )
    _set_model_field(
        model,
        "basis_order_params",
        jnp.asarray(
            [
                s.basis.basis_order if s.basis is not None else (0,) * 6
                for s in segments
            ],
            dtype=float,
        ),
    )
    _set_model_field(
        model,
        "cross_section_geometry_index",
        jnp.asarray(
            [int(s.link.cross_section_geometry) for s in segments], dtype=jnp.int32
        ),
    )
    for name, profiles in zip(
        (
            "radius_params",
            "height_params",
            "width_params",
            "semi_major_params",
            "semi_minor_params",
        ),
        zip(*section_profiles, strict=True),
        strict=True,
    ):
        _set_model_field(model, name, jnp.asarray(profiles, dtype=float))

    active_selector = jnp.concatenate(strain_selector, axis=0)
    active_dof_map = build_active_dof_basis(active_selector)
    permutation = []
    offset = 0
    for segment in model.params.segments:
        joint_dof = segment.joint.stiffness.shape[0]
        permutation.extend(range(offset, offset + joint_dof))
        offset += joint_dof
        permutation.extend(
            offset + column
            for column in coordinate_order(segment.strain_parameterization)
        )
        offset += segment.strain_parameterization.num_coordinates
    if permutation != list(range(offset)):
        active_dof_map = active_dof_map[:, jnp.asarray(permutation, dtype=jnp.int32)]
    _set_model_field(model, "active_dof_map", active_dof_map)
    _set_model_field(
        model,
        "num_internal_dofs",
        int(jnp.sum(dofs_per_segment, axis=(0, 1), dtype=int)),
    )
    _set_model_field(
        model, "num_padded_dofs", int(jnp.array(n_segments * 2 * max_dof, dtype=int))
    )
    _set_model_field(model, "num_actuators", model.num_internal_dofs)
    _set_model_field(model, "g", jnp.concatenate([jnp.zeros(3), jnp.array(g)]))
    _set_model_field(
        model,
        "segment_end_positions",
        jnp.cumsum(jnp.concatenate([jnp.zeros(1), segment_lengths])),
    )

    if p0 is None:
        p0_arr = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    else:
        p0_arr = jnp.asarray(p0, dtype=jnp.float64)
    validate_quaternion_base_pose("p0", p0_arr, (7,))
    _set_model_field(model, "g0", poses.quaternion_pose_to_transform(p0_arr))
