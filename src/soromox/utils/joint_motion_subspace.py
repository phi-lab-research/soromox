__all__ = [
    "joint_wrench_projection_jvp",
    "joint_twist_configuration_jacobian",
    "motion_subspace_with_derivatives",
    "motion_subspace_wrench_jacobian",
]

import jax.numpy as jnp
from jax import Array, vmap

from soromox.utils.lie_algebra import se3


def motion_subspace_with_derivatives(
    Magnus,
    B_Magnus,
    qd,
    qdd,
    eps,
    *,
    B_Magnus_dot=None,
    B_Magnus_ddot=None,
    tangent_eps=None,
    q_directions=None,
) -> tuple[Array, ...]:
    """Return full derivative blocks for a linear or quadratic integrated twist.

    ``B_Magnus = d(Magnus)/dq``, ``B_Magnus_dot = d(B_Magnus)/dt`` and
    ``B_Magnus_ddot = d(B_Magnus)[qdd]`` have shape ``(6, local_dofs)``.
    The increment is at most quadratic in configuration, so its Hessian is
    constant. ``eps`` controls the pose evaluation; optional ``tangent_eps``
    selects a separate tangent-map threshold, defaulting to ``eps``.

    Returns ``g, S, Sd, deta_dq, detad_dq``, where
    ``deta_dq = d(S@qd)/dq`` and ``detad_dq = d(S@qdd + Sd@qd)/dq``,
    in the proximal spatial convention. The last four arrays have shape
    ``(6, local_dofs)``. Velocities and accelerations are held fixed in
    configuration derivatives.

    Optional ``q_directions`` has shape ``(local_dofs, directions)`` and
    contracts the last two outputs to shape ``(6, directions)``. Constant
    bases perform this contraction inside the analytical kernel.
    """
    tangent_eps = eps if tangent_eps is None else tangent_eps
    if B_Magnus_dot is None and B_Magnus_ddot is None:
        g, S, Sd, deta_dq, dS_qdd_dq, dSd_qd_dq = _integrated_twist_derivative_blocks(
            Magnus,
            B_Magnus,
            B_Magnus @ qd,
            B_Magnus @ qdd,
            tangent_eps,
            q_directions,
            pose_eps=eps,
        )
        detad_dq = dS_qdd_dq + dSd_qd_dq
        return g, S, Sd, deta_dq, detad_dq
    B_Magnus_dot = jnp.zeros_like(B_Magnus) if B_Magnus_dot is None else B_Magnus_dot
    B_Magnus_ddot = jnp.zeros_like(B_Magnus) if B_Magnus_ddot is None else B_Magnus_ddot
    eye = jnp.eye(6, dtype=Magnus.dtype)
    Magnusd = B_Magnus @ qd
    Magnusdd = B_Magnus @ qdd + B_Magnus_dot @ qd
    g, T, Td, deta_dMagnus, dT_Magnusdd_dMagnus, dTd_Magnusd_dMagnus = (
        _integrated_twist_derivative_blocks(
            Magnus,
            eye,
            Magnusd,
            Magnusdd,
            tangent_eps,
            pose_eps=eps,
        )
    )
    S = T @ B_Magnus
    Sd = Td @ B_Magnus + T @ B_Magnus_dot
    deta_dq = deta_dMagnus @ B_Magnus + T @ B_Magnus_dot
    detad_dq = (
        (dT_Magnusdd_dMagnus + dTd_Magnusd_dMagnus) @ B_Magnus
        + (Td + deta_dMagnus) @ B_Magnus_dot
        + T @ B_Magnus_ddot
    )
    if q_directions is not None:
        deta_dq = deta_dq @ q_directions
        detad_dq = detad_dq @ q_directions
    return g, S, Sd, deta_dq, detad_dq


def motion_subspace_wrench_jacobian(
    Magnus, B_Magnus, wrench, eps, *, Magnus_hessian_factors=None
) -> Array:
    """Differentiate ``(T(Magnus) @ B_Magnus).T @ wrench`` as a full block.

    ``B_Magnus`` has shape ``(6, local_dofs)``. For a constant basis, omit
    ``Magnus_hessian_factors``. For a quadratic Magnus increment, supply
    ``(comm_coeff, B_Z1, B_Z2)``; the coefficient includes physical
    cell length squared. These factors contract the Hessian without forming
    a rank-three tensor. The wrench ``wrench`` is fixed in the proximal frame.
    """
    wrench_jacobian = _integrated_wrench_projection_jacobian(
        Magnus, B_Magnus, wrench, eps
    )
    if Magnus_hessian_factors is None:
        return wrench_jacobian
    comm_coeff, B_Z1, B_Z2 = Magnus_hessian_factors
    tangent_wrench = se3.left_jacobian(Magnus, eps=eps).T @ wrench
    wrench_basis_jacobian = B_Z1.T @ se3.coadjoint_bar(tangent_wrench) @ B_Z2
    return wrench_jacobian + comm_coeff * (
        wrench_basis_jacobian + wrench_basis_jacobian.T
    )


def _integrated_twist_derivative_blocks(
    Magnus, B_Magnus, Magnusd, Magnusdd, eps, q_directions=None, *, pose_eps=None
) -> tuple[Array, ...]:
    """Shared closed-form blocks for a twist and arbitrary coordinate map.

    PCS supplies its constant strain map directly; the variable-basis helper
    uses twist-space blocks and applies the basis chain rule. Optional
    contracted configuration directions retain the existing PCS fast path.
    """

    # Coefficient derivatives are with respect to x = ||Magnus[:3]||**2.
    # Using x avoids divisions by the rotation angle, including at zero.
    angle_sq = jnp.dot(Magnus[:3], Magnus[:3])
    angle_sq_rate = 2.0 * jnp.dot(Magnus[:3], Magnusd[:3])
    coefficients, coefficient_x_derivatives, coefficient_x_second_derivatives = (
        se3._left_jacobian_coefficients_with_x_derivatives(angle_sq, eps)
    )

    ad_Magnus = se3.small_adjoint(Magnus)
    ad_Magnus_p2 = ad_Magnus @ ad_Magnus
    ad_Magnus_p3 = ad_Magnus_p2 @ ad_Magnus
    ad_Magnus_p4 = ad_Magnus_p3 @ ad_Magnus
    ad_Magnus_p = jnp.stack((ad_Magnus, ad_Magnus_p2, ad_Magnus_p3, ad_Magnus_p4))

    ad_Magnusd = se3.small_adjoint(Magnusd)
    ad_Magnus_p2d = ad_Magnusd @ ad_Magnus + ad_Magnus @ ad_Magnusd
    ad_Magnus_p3d = ad_Magnus_p2d @ ad_Magnus + ad_Magnus_p2 @ ad_Magnusd
    ad_Magnus_p4d = ad_Magnus_p3d @ ad_Magnus + ad_Magnus_p3 @ ad_Magnusd
    ad_Magnus_pd = jnp.stack((ad_Magnusd, ad_Magnus_p2d, ad_Magnus_p3d, ad_Magnus_p4d))

    identity = jnp.eye(6, dtype=Magnus.dtype)
    g = se3.exp(Magnus, eps=eps if pose_eps is None else pose_eps)
    T = identity + sum(coefficients[r] * ad_Magnus_p[r] for r in range(4))
    Td = sum(
        coefficient_x_derivatives[r] * angle_sq_rate * ad_Magnus_p[r]
        + coefficients[r] * ad_Magnus_pd[r]
        for r in range(4)
    )
    S = T @ B_Magnus
    Sd = Td @ B_Magnus
    Z_derivative = B_Magnus if q_directions is None else B_Magnus @ q_directions
    angle_sq_directions = 2.0 * (Magnus[:3] @ Z_derivative[:3])
    angle_sq_rate_directions = 2.0 * (Magnusd[:3] @ Z_derivative[:3])

    def _adjoint_power_or_eye(k: int) -> Array:
        return identity if k < 0 else ad_Magnus_p[k]

    def _sum_terms(terms) -> Array:
        return jnp.sum(jnp.stack(terms), axis=0)

    dSdq_qd_terms = []
    dSdq_qdd_terms = []
    dSddq_qd_terms = []
    for r in range(4):
        adjr = ad_Magnus_p[r]
        adjrd = ad_Magnus_pd[r]

        dSdq_qd_terms.append(
            coefficient_x_derivatives[r]
            * jnp.outer(
                adjr @ Magnusd,
                angle_sq_directions,
            )
        )

        dSdq_qdd_terms.append(
            coefficient_x_derivatives[r]
            * jnp.outer(
                adjr @ Magnusdd,
                angle_sq_directions,
            )
        )

        term1 = jnp.outer(
            (
                coefficient_x_second_derivatives[r] * angle_sq_rate * adjr
                + coefficient_x_derivatives[r] * adjrd
            )
            @ Magnusd,
            angle_sq_directions,
        )
        term2 = coefficient_x_derivatives[r] * jnp.outer(
            adjr @ Magnusd,
            angle_sq_rate_directions,
        )

        dSddq_qd_terms.extend([term1, term2])
        for u in range(1, r + 2):
            ad_Magnus_p1 = _adjoint_power_or_eye(u - 2)
            ad_Magnus_p2 = _adjoint_power_or_eye(r - u)

            dSdq_qd_terms.append(
                -coefficients[r]
                * (
                    ad_Magnus_p1
                    @ se3.small_adjoint(ad_Magnus_p2 @ Magnusd)
                    @ Z_derivative
                )
            )
            dSdq_qdd_terms.append(
                -coefficients[r]
                * (
                    ad_Magnus_p1
                    @ se3.small_adjoint(ad_Magnus_p2 @ Magnusdd)
                    @ Z_derivative
                )
            )
            dSddq_qd_terms.append(
                -coefficient_x_derivatives[r]
                * angle_sq_rate
                * (
                    ad_Magnus_p1
                    @ se3.small_adjoint(ad_Magnus_p2 @ Magnusd)
                    @ Z_derivative
                )
            )

            for p in range(1, u):
                ad_Magnus_p3 = _adjoint_power_or_eye(p - 2)
                ad_Magnus_p4 = _adjoint_power_or_eye(u - p - 2)

                dSddq_qd_terms.append(
                    -coefficients[r]
                    * (
                        ad_Magnus_p3
                        @ se3.small_adjoint(
                            ad_Magnus_p4 @ ad_Magnus_pd[0] @ ad_Magnus_p2 @ Magnusd
                        )
                        @ Z_derivative
                    )
                )

            for p in range(1, r - u + 2):
                ad_Magnus_p3 = _adjoint_power_or_eye(p - 2)
                ad_Magnus_p4 = _adjoint_power_or_eye(r - u - p)

                dSddq_qd_terms.append(
                    -coefficients[r]
                    * (
                        ad_Magnus_p1
                        @ ad_Magnus_pd[0]
                        @ ad_Magnus_p3
                        @ se3.small_adjoint(ad_Magnus_p4 @ Magnusd)
                        @ Z_derivative
                    )
                )

    dSdq_qd = _sum_terms(dSdq_qd_terms)
    dSdq_qdd = _sum_terms(dSdq_qdd_terms)
    dSddq_qd = _sum_terms(dSddq_qd_terms)

    return (g, S, Sd, dSdq_qd, dSdq_qdd, dSddq_qd)


def joint_twist_configuration_jacobian(H, B_xi, xi_ref, q, qd, eps) -> Array:
    """
    Compute the configuration Jacobian of the joint twist ``S(q) @ qd``.

    Args:
        H: Scalar interval length.
        B_xi: Strain basis matrix, shape (6, num_dofs).
        xi_ref: Reference strain vector, shape (6,).
        q: Generalized coordinates, shape (num_dofs,).
        qd: Generalized velocities, shape (num_dofs,).
        eps: Minimum small-angle threshold for the shared SE(3) coefficient
            series. A dtype-aware threshold also protects near-zero evaluation.

    Returns:
        dSdq_qd: Jacobian of ``S(q) @ qd`` with respect to ``q``, shape
            ``(6, num_dofs)``.
    """

    xi = B_xi @ q + xi_ref
    Magnus = H * xi
    B_Magnus = H * B_xi
    Magnusd = B_Magnus @ qd

    angle_sq = jnp.dot(Magnus[:3], Magnus[:3])
    coefficients, coefficient_x_derivatives = (
        se3._left_jacobian_coefficients_and_x_derivatives(angle_sq, eps)
    )

    # Powers of ad_Omega
    ad_Magnus = se3.small_adjoint(Magnus)
    ad_Magnus_p2 = ad_Magnus @ ad_Magnus
    ad_Magnus_p3 = ad_Magnus_p2 @ ad_Magnus
    ad_Magnus_p4 = ad_Magnus_p3 @ ad_Magnus

    ad_Magnus_p = jnp.stack(
        (
            ad_Magnus,
            ad_Magnus_p2,
            ad_Magnus_p3,
            ad_Magnus_p4,
        )
    )

    I6 = jnp.eye(6, dtype=Magnus.dtype)

    def _adjoint_power_or_eye(k: int) -> Array:
        return I6 if k < 0 else ad_Magnus_p[k]

    angle_sq_directions = 2.0 * (Magnus[:3] @ B_Magnus[:3, :])

    result = jnp.zeros_like(B_Magnus)

    for r in range(4):
        adjr = ad_Magnus_p[r]

        result = result + coefficient_x_derivatives[r] * jnp.outer(
            adjr @ Magnusd,
            angle_sq_directions,
        )

        for u in range(1, r + 2):
            adj1 = _adjoint_power_or_eye(u - 2)
            adj2 = _adjoint_power_or_eye(r - u)

            result = result - coefficients[r] * (
                adj1 @ se3.small_adjoint(adj2 @ Magnusd) @ B_Magnus
            )

    return result


def _integrated_wrench_projection_jacobian(Magnus, B_Magnus, wrench, eps) -> Array:
    """Shared constant-map contraction of the tangent-map derivative."""
    angle_sq = jnp.dot(Magnus[:3], Magnus[:3])
    coefficients, coefficient_x_derivatives = (
        se3._left_jacobian_coefficients_and_x_derivatives(angle_sq, eps)
    )

    ad_Magnus = se3.small_adjoint(Magnus)
    ad_Magnus_p2 = ad_Magnus @ ad_Magnus
    ad_Magnus_p3 = ad_Magnus_p2 @ ad_Magnus
    ad_Magnus_p4 = ad_Magnus_p3 @ ad_Magnus
    ad_Magnus_p = jnp.stack((ad_Magnus, ad_Magnus_p2, ad_Magnus_p3, ad_Magnus_p4))
    identity = jnp.eye(6, dtype=Magnus.dtype)

    def adjoint_power_or_eye(power: int) -> Array:
        return identity if power < 0 else ad_Magnus_p[power]

    def contracted_adjoint_term(adj1: Array, adj2: Array) -> Array:
        direction_twists = adj2 @ B_Magnus
        transported_wrench = adj1.T @ wrench
        coadjoint_actions = vmap(
            se3.coadjoint_action,
            in_axes=(1, None),
            out_axes=1,
        )(direction_twists, transported_wrench)
        return coadjoint_actions.T @ B_Magnus

    angle_sq_directions = 2.0 * (Magnus[:3] @ B_Magnus[:3, :])

    result = jnp.zeros((B_Magnus.shape[1], B_Magnus.shape[1]), dtype=Magnus.dtype)
    for r in range(4):
        directional_coefficients = wrench @ ad_Magnus_p[r] @ B_Magnus
        result = result + (
            coefficient_x_derivatives[r]
            * jnp.outer(directional_coefficients, angle_sq_directions)
        )
        for u in range(1, r + 2):
            adj1 = adjoint_power_or_eye(u - 2)
            adj2 = adjoint_power_or_eye(r - u)
            result = result + coefficients[r] * contracted_adjoint_term(
                adj1,
                adj2,
            )
    return result


def joint_wrench_projection_jvp(
    H,
    B_xi,
    xi_ref,
    q,
    wrench,
    q_directions,
    eps,
) -> Array:
    """Apply ``d(S.T @ wrench) / dq`` to one or more directions.

    This is the directional counterpart of :func:`motion_subspace_wrench_jacobian`. It
    contracts the configuration directions inside each analytical term and
    therefore never materializes the square generalized-coordinate Jacobian.

    Args:
        H: Scalar interval length.
        B_xi: Strain basis matrix with shape ``(6, num_dofs)``.
        xi_ref: Reference strain vector with shape ``(6,)``.
        q: Generalized coordinates with shape ``(num_dofs,)``.
        wrench: Spatial dual vector with shape ``(6,)``.
        q_directions: Configuration directions with shape
            ``(num_dofs, num_directions)``.
        eps: Minimum small-angle threshold for the shared, dtype-aware SE(3)
            coefficient series.

    Returns:
        Directional derivatives with shape
        ``(num_dofs, num_directions)``.
    """
    xi = B_xi @ q + xi_ref
    Magnus = H * xi
    B_Magnus = H * B_xi
    angle_sq = jnp.dot(Magnus[:3], Magnus[:3])
    coefficients, coefficient_x_derivatives = (
        se3._left_jacobian_coefficients_and_x_derivatives(angle_sq, eps)
    )

    ad_Magnus = se3.small_adjoint(Magnus)
    ad_Magnus_p2 = ad_Magnus @ ad_Magnus
    ad_Magnus_p3 = ad_Magnus_p2 @ ad_Magnus
    ad_Magnus_p4 = ad_Magnus_p3 @ ad_Magnus
    ad_Magnus_p = jnp.stack((ad_Magnus, ad_Magnus_p2, ad_Magnus_p3, ad_Magnus_p4))
    identity = jnp.eye(6, dtype=Magnus.dtype)
    direction_strains = B_Magnus @ q_directions

    def adjoint_power_or_eye(power: int) -> Array:
        return identity if power < 0 else ad_Magnus_p[power]

    def contracted_adjoint_term(adj1: Array, adj2: Array) -> Array:
        coordinate_twists = adj2 @ B_Magnus
        transported_wrench = adj1.T @ wrench
        coadjoint_actions = vmap(
            se3.coadjoint_action,
            in_axes=(1, None),
            out_axes=1,
        )(coordinate_twists, transported_wrench)
        return coadjoint_actions.T @ direction_strains

    angle_sq_directions = 2.0 * (Magnus[:3] @ direction_strains[:3, :])

    result = jnp.zeros(
        (q.shape[0], q_directions.shape[1]),
        dtype=q.dtype,
    )
    for r in range(4):
        directional_coefficients = wrench @ ad_Magnus_p[r] @ B_Magnus
        result = result + (
            coefficient_x_derivatives[r]
            * jnp.outer(directional_coefficients, angle_sq_directions)
        )
        for u in range(1, r + 2):
            adj1 = adjoint_power_or_eye(u - 2)
            adj2 = adjoint_power_or_eye(r - u)
            result = result + coefficients[r] * contracted_adjoint_term(
                adj1,
                adj2,
            )
    return result
