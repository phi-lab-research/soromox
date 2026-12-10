"""Sectional material evaluation and work-conjugate GVS force projection."""

import equinox as eqx
import jax
import jax.numpy as jnp

from soromox.systems.components.materials import (
    IsotropicMaterial,
    SectionalLinearMaterial,
)
from soromox.utils.integration import gauss_quadrature

from . import _kinematics, _sampling
from .strain_parameterization import FixedBasisStrainParameterization


def sectional_operators(link, layout, points):
    """Physical elastic/viscous operators at normalized reference abscissae."""
    material = link.material
    if isinstance(material, SectionalLinearMaterial):
        return (
            jnp.broadcast_to(material.elastic, (points.size, 6, 6)),
            jnp.broadcast_to(material.viscous, (points.size, 6, 6)),
        )
    if not isinstance(material, IsotropicMaterial):
        raise ValueError("General strain mechanics requires a sectional material.")
    from .construction import section_dimensions_at_points

    outer, inner = section_dimensions_at_points(
        link.cross_section_coefficients, layout, points
    )
    shear = material._resolved_shear_modulus()
    poisson = material.young_modulus / (2 * shear) - 1
    young, shear_diagonal, damping = layout.constitutive_law.material_diagonals(
        layout.cross_section_geometry, outer, inner, poisson_ratio=poisson
    )
    elastic = material.young_modulus * young + shear * shear_diagonal
    viscous = (
        0.0
        if material.material_damping_coefficient is None
        else material.material_damping_coefficient
    ) * damping
    return jax.vmap(jnp.diag)(elastic), jax.vmap(jnp.diag)(viscous)


@eqx.filter_jit
def projected_matrices(segment, layout, scale_angular):
    """Prepare constant matrices only where the field is structurally linear."""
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


def uses_warp_material(model):
    """Whether ordinary material evaluation uses the native Warp executor."""
    return model._supports_warp_strain and (
        model.backend == "warp"
        or (model.backend == "auto" and jax.default_backend() == "gpu")
    )


@eqx.filter_custom_jvp
def material_response(model, q, *, kind):
    """Dispatch physical material integration; transformations use the JAX reference."""
    if uses_warp_material(model):
        from soromox.execution.warp.gvs.material import (
            GVSMaterialOperands,
            execute_material_response,
        )

        _, internal = model.split_configuration(q)
        values = execute_material_response(
            GVSMaterialOperands.from_model(model), internal[None]
        )
        if kind == "energy":
            return values[0][0]
        if kind == "force":
            return jnp.pad(values[1][0], (model.num_base_velocities, 0))
        return jnp.pad(
            values[2][0],
            ((model.num_base_velocities, 0), (model.num_base_velocities, 0)),
        )
    return _material_response_jax(model, q, kind=kind)


@material_response.def_jvp
def _material_response_jvp(primals, tangents, *, kind):
    return eqx.filter_jvp(
        lambda model, q: _material_response_jax(model, q, kind=kind), primals, tangents
    )


def _material_response_jax(model, q, *, kind, qd=None):
    """Intrinsic energy, force, damping matrix or combined passive effort.

    ``kind="passive"`` projects elastic and viscous stress together, using
    ``qd`` without constructing a generalized damping matrix. Attachments
    are handled by the host model.
    """
    blocks = []
    energy = jnp.zeros((), dtype=q.dtype)
    if kind == "passive":
        _, internal_qd = model.split_velocity(qd)
    for i, (q_joint, q_link, offset) in enumerate(
        _kinematics.segment_coordinates(model, q)
    ):
        segment = model.params.segments[i]
        if kind == "passive":
            qd_joint = internal_qd[offset : offset + q_joint.size]
            qd_link = internal_qd[
                offset + q_joint.size : offset + q_joint.size + q_link.size
            ]
            blocks.append(
                segment.joint.stiffness @ q_joint + segment.joint.damping @ qd_joint
            )
        elif kind == "damping":
            blocks.append(segment.joint.damping)
        elif kind == "force":
            blocks.append(segment.joint.stiffness @ q_joint)
        else:
            energy = energy + 0.5 * q_joint @ segment.joint.stiffness @ q_joint
        link = segment.link
        if link.material is None:
            if (
                type(segment.strain_parameterization)
                is not FixedBasisStrainParameterization
            ):
                raise ValueError(
                    "General strain mechanics requires link.material; use coordinate-space passive elements for generalized matrices."
                )
            if kind == "passive":
                blocks.append(link.stiffness @ q_link + link.damping @ qd_link)
            elif kind == "damping":
                blocks.append(link.damping)
            elif kind == "force":
                blocks.append(link.stiffness @ q_link)
            else:
                energy = energy + 0.5 * q_link @ link.stiffness @ q_link
            continue
        # The normalized rule is prepared with the model; only physical length
        # and material operators change during evaluation. Slice away padding.
        count = model.structure.segments[i].num_gauss_points + 2
        points = model.integration_points[i, :count]
        weights = model.integration_weights[i, :count]
        weights = link.length * weights
        elastic, viscous = sectional_operators(
            link, model.structure.segments[i].link, points
        )
        if kind == "energy":
            strain = jax.vmap(
                lambda x, i=i, q_link=q_link: _kinematics.sample(model, i, x, q_link)
            )(points)
            increment = strain - link.reference_strain
            energy = energy + 0.5 * jnp.einsum(
                "p,pa,pab,pb->", weights, increment, elastic, increment
            )
        else:
            strain, gradient = jax.vmap(
                lambda x, i=i, q_link=q_link: _kinematics.sample(
                    model, i, x, q_link, linearize=True
                )
            )(points)
            if kind == "passive":
                strain_rate = jnp.einsum("pai,i->pa", gradient, qd_link)
                stress = jnp.einsum(
                    "pab,pb->pa", elastic, strain - link.reference_strain
                )
                stress = stress + jnp.einsum("pab,pb->pa", viscous, strain_rate)
                blocks.append(jnp.einsum("p,pai,pa->i", weights, gradient, stress))
            elif kind == "force":
                blocks.append(
                    jnp.einsum(
                        "p,pai,pab,pb->i",
                        weights,
                        gradient,
                        elastic,
                        strain - link.reference_strain,
                    )
                )
            else:
                blocks.append(
                    jnp.einsum(
                        "p,pai,pab,pbj->ij", weights, gradient, viscous, gradient
                    )
                )
    if kind == "energy":
        return energy
    if kind in ("force", "passive"):
        return jnp.pad(jnp.concatenate(blocks), (model.num_base_velocities, 0))
    result = jax.scipy.linalg.block_diag(*blocks)
    return jnp.pad(
        result, ((model.num_base_velocities, 0), (model.num_base_velocities, 0))
    )


def force_jacobians(model, q, qd, *, damping_only=False):
    """Intrinsic material tangents, including changing virtual-work projection."""
    q_blocks, v_blocks = [], []
    _, internal_velocity = model.split_velocity(qd)
    for i, (q_joint, q_link, offset) in enumerate(
        _kinematics.segment_coordinates(model, q)
    ):
        segment = model.params.segments[i]
        q_blocks.append(
            jnp.zeros_like(segment.joint.stiffness)
            if damping_only
            else segment.joint.stiffness
        )
        v_blocks.append(segment.joint.damping)
        link, field = segment.link, segment.strain_parameterization
        if link.material is None:
            q_blocks.append(
                jnp.zeros_like(link.stiffness) if damping_only else link.stiffness
            )
            v_blocks.append(link.damping)
            continue
        # The normalized rule is prepared with the model; only physical length
        # and material operators change during evaluation. Slice away padding.
        count = model.structure.segments[i].num_gauss_points + 2
        points = model.integration_points[i, :count]
        weights = model.integration_weights[i, :count]
        elastic, viscous = sectional_operators(
            link, model.structure.segments[i].link, points
        )
        velocity = internal_velocity[
            offset + q_joint.size : offset + q_joint.size + q_link.size
        ]
        scale = 1 / link.length if model.scale_rotational_basis_by_length else 1.0

        def station(
            s,
            sigma,
            upsilon,
            field=field,
            link=link,
            q_link=q_link,
            velocity=velocity,
            scale=scale,
        ):
            def direction(dq):
                value, change = _sampling.strain_motion_jvp(
                    field,
                    link.reference_strain,
                    s,
                    q_link,
                    jnp.zeros_like(q_link),
                    None,
                    jnp.zeros_like(link.reference_strain),
                    jnp.zeros_like(s),
                    dq,
                    jnp.zeros_like(q_link),
                    angular_scale=scale,
                )
                strain, g, _ = value
                _, dg, _ = change
                result = dg.T @ upsilon @ g @ velocity + g.T @ upsilon @ dg @ velocity
                if not damping_only:
                    result = (
                        result
                        + dg.T @ sigma @ (strain - link.reference_strain)
                        + g.T @ sigma @ g @ dq
                    )
                return result, g.T @ upsilon @ g

            columns, damping = jax.vmap(direction, in_axes=1, out_axes=(1, 0))(
                jnp.eye(q_link.size, dtype=q.dtype)
            )
            return columns, damping[0]

        # A zero-coordinate link still contributes its geometry, but no force block.
        if q_link.size:
            stiffness, damping = jax.vmap(station)(points, elastic, viscous)
            q_blocks.append(link.length * jnp.einsum("p,pij->ij", weights, stiffness))
            v_blocks.append(link.length * jnp.einsum("p,pij->ij", weights, damping))
        else:
            q_blocks.append(jnp.zeros((0, 0), dtype=q.dtype))
            v_blocks.append(jnp.zeros((0, 0), dtype=q.dtype))
    return (
        jnp.pad(
            jax.scipy.linalg.block_diag(*q_blocks),
            ((model.num_base_velocities, 0), (model.num_base_coordinates, 0)),
        ),
        jnp.pad(
            jax.scipy.linalg.block_diag(*v_blocks),
            ((model.num_base_velocities, 0), (model.num_base_velocities, 0)),
        ),
    )
