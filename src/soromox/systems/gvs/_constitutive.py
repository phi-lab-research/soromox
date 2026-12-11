"""Sectional material evaluation and work-conjugate GVS force projection."""

import equinox as eqx
import jax
import jax.numpy as jnp

from soromox.execution.warp.loader import load_material_evaluator

from . import _kinematics, _sampling
from ._material import sectional_operators
from .strain_parameterization import FixedBasisStrainParameterization


def uses_warp_material(model):
    """Whether ordinary material evaluation uses the native Warp executor.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.

    Returns:
        True when ordinary material values should execute through native Warp.
    """
    return model._supports_warp_strain and (
        model.backend == "warp"
        or (model.backend == "auto" and jax.default_backend() == "gpu")
    )


@eqx.filter_custom_jvp
def material_response(model, q, *, kind):
    """Dispatch physical material integration; transformations use the JAX reference.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        kind: Requested material response or native strain-family tag, as specified by
            the caller.

    Returns:
        Selected intrinsic energy scalar, elastic-force vector, or generalized damping
        matrix.
    """
    if uses_warp_material(model):
        _, internal = model.split_configuration(q)
        values = load_material_evaluator()(model, internal[None])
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
    """Material response and its directional derivative, with matching shapes.

    Args:
        primals: Primal arguments in the decorated function signature order.
        tangents: Corresponding tangent arguments; ``None`` denotes an inactive input.
        kind: Requested material response or native strain-family tag, as specified by
            the caller.

    Returns:
        Material response and its directional derivative, with matching shapes.
    """
    return eqx.filter_jvp(
        lambda model, q: _material_response_jax(model, q, kind=kind), primals, tangents
    )


def _material_response_jax(model, q, *, kind, qd=None):
    """Intrinsic energy, force, damping matrix or combined passive effort.

    ``kind="passive"`` projects elastic and viscous stress together, using
    ``qd`` without constructing a generalized damping matrix. Attachments
    are handled by the host model.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        kind: Requested material response or native strain-family tag, as specified by
            the caller.
        qd: Generalized velocities corresponding to the configuration.

    Returns:
        Selected intrinsic energy, elastic force, damping matrix, or combined passive
        effort.
    """
    blocks, arguments, positions = [], [], []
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
        scale = (
            1 / link.length
            if model.scale_rotational_basis_by_length
            else jnp.ones_like(link.length)
        )
        arguments.append(
            (
                segment.strain_parameterization,
                link.reference_strain,
                scale,
                points,
                weights,
                elastic,
                viscous,
                q_link,
                qd_link if kind == "passive" else jnp.zeros_like(q_link),
            )
        )
        positions.append(len(blocks))
        if kind != "energy":
            blocks.append(None)

    def response(*args):
        return _material_response_at_points(*args, kind=kind)

    values = _sampling.map_strain_segments(response, arguments)
    if kind == "energy":
        for value in values:
            energy = energy + value
    else:
        for position, value in zip(positions, values, strict=True):
            blocks[position] = value
    if kind == "energy":
        return energy
    if kind in ("force", "passive"):
        return jnp.pad(jnp.concatenate(blocks), (model.num_base_velocities, 0))
    result = jax.scipy.linalg.block_diag(*blocks)
    return jnp.pad(
        result, ((model.num_base_velocities, 0), (model.num_base_velocities, 0))
    )


def _material_response_at_points(
    field, reference, scale, points, weights, elastic, viscous, q_link, qd_link, *, kind
):
    """Integrate one link's energy or work-conjugate material response.

    All numeric inputs are explicit so matching segment layouts can share a
    vectorized evaluation while retaining distinct material and strain values.
    """
    if kind == "energy":
        strain = jax.vmap(
            lambda s: _sampling.evaluate_strain(
                field, reference, s, q_link, angular_scale=scale
            )
        )(points)
        increment = strain - reference
        return 0.5 * jnp.einsum("p,pa,pab,pb->", weights, increment, elastic, increment)
    strain, gradient = jax.vmap(
        lambda s: _sampling.linearize_strain(
            field, reference, s, q_link, angular_scale=scale
        )
    )(points)
    if kind == "passive":
        strain_rate = jnp.einsum("pai,i->pa", gradient, qd_link)
        stress = jnp.einsum("pab,pb->pa", elastic, strain - reference)
        stress = stress + jnp.einsum("pab,pb->pa", viscous, strain_rate)
        return jnp.einsum("p,pai,pa->i", weights, gradient, stress)
    if kind == "force":
        return jnp.einsum(
            "p,pai,pab,pb->i", weights, gradient, elastic, strain - reference
        )
    return jnp.einsum("p,pai,pab,pbj->ij", weights, gradient, viscous, gradient)


def force_jacobians(model, q, qd, *, damping_only=False):
    """Intrinsic material tangents, including changing virtual-work projection.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        qd: Generalized velocities corresponding to the configuration.
        damping_only: Whether to omit the elastic contribution and differentiate viscous
            effort only.

    Returns:
        Jacobians of intrinsic passive effort with respect to configuration and
        velocity.
    """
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
            """Differentiate the work-conjugate effort at one material station.

            Args:
                s: Backbone abscissa at which to evaluate the requested quantity.
                sigma: Physical sectional elastic matrix, shape ``(6, 6)``.
                upsilon: Physical sectional viscous matrix, shape ``(6, 6)``.
                field: Strain parameterization with static coordinate layout and numeric
                    leaves.
                link: Physical link parameters including reference strain, section, and
                    material.
                q_link: Active link coordinates in public parameterization order, shape
                    ``(n,)``.
                velocity: Local spatial or coordinate velocity used in the contraction.
                scale: Angular strain scale for this link.

            Returns:
                Coordinate and velocity effort derivatives at one quadrature station.
            """

            def direction(dq):
                """Evaluate one coordinate direction of the station effort.

                Args:
                    dq: Configuration direction with the same shape as ``q``.

                Returns:
                    One coordinate-effort derivative column and the local damping
                    matrix.
                """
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
