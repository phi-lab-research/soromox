"""Analytical SE(3) motion-subspace derivatives of integrated twist mappings."""

__all__ = [
    "motion_subspace_with_derivatives",
    "motion_subspace_wrench_jacobian",
]

import jax.numpy as jnp
from jax import Array, vmap

from soromox.utils.lie_algebra import se3


def motion_subspace_with_derivatives(
    omega: Array,
    basis: Array,
    qd: Array,
    qdd: Array,
    eps: float | Array,
    *,
    basis_dot: Array | None = None,
    basis_acceleration: Array | None = None,
    tangent_eps: float | Array | None = None,
    q_directions: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Evaluate an SE(3) motion subspace and its configuration derivatives.

    The integrated twist ``omega(q)`` may be affine or quadratic in configuration.
    Its Hessian must be constant. All spatial vectors use the proximal frame
    and angular-first ordering. With ``T = J_l(omega)``, the local velocity is
    ``eta = S @ qd`` and acceleration is ``etad = S @ qdd + Sd @ qd``.
    Configuration derivatives hold ``qd`` and ``qdd`` fixed.

    Args:
        omega: Integrated twist, shape ``(6,)``, including any interval scaling.
        basis: Coordinate Jacobian ``d(omega)/dq``, shape ``(6, n)``.
            Includes the same integration scaling as ``omega``.
        qd: Local coordinate velocities, shape ``(n,)``.
        qdd: Local coordinate accelerations, shape ``(n,)``.
        eps: Small-angle threshold for the SE(3) exponential. Also used for
            the dtype-aware tangent-map coefficient series unless overridden.
        basis_dot: Contraction ``D(basis)[qd]``, shape ``(6, n)``.
            Omit for a constant basis; otherwise supply this contraction.
        basis_acceleration: Contraction ``D(basis)[qdd]``, shape ``(6, n)``.
            Omit for a constant basis; otherwise supply this contraction.
            This equals the second time derivative of the basis only because
            ``omega`` is at most quadratic in configuration.
        tangent_eps: Optional separate threshold for the tangent-map series.
            Defaults to ``eps``; a dtype-aware threshold also applies.
        q_directions: Optional configuration directions, shape ``(n, k)``.
            Contracts the last two outputs; for a constant basis this happens
            inside the derivative kernel without forming full Jacobians.

    Returns:
        Tuple ``(g, S, Sd, deta_dq, detad_dq)``. ``g = exp(omega)`` has shape
        ``(4, 4)``. ``S = T @ basis`` and its time derivative ``Sd`` have shape
        ``(6, n)``. ``deta_dq`` and ``detad_dq`` are the configuration Jacobians
        of the local velocity and acceleration, each with shape ``(6, n)``,
        or their products with ``q_directions``, each with shape ``(6, k)``.
    """
    tangent_eps = eps if tangent_eps is None else tangent_eps
    if basis_dot is None and basis_acceleration is None:
        g, S, Sd, deta_dq, dS_qdd_dq, dSd_qd_dq = _integrated_twist_derivative_blocks(
            omega,
            basis,
            basis @ qd,
            basis @ qdd,
            tangent_eps,
            q_directions,
            pose_eps=eps,
        )
        detad_dq = dS_qdd_dq + dSd_qd_dq
        return g, S, Sd, deta_dq, detad_dq
    basis_dot = jnp.zeros_like(basis) if basis_dot is None else basis_dot
    basis_acceleration = (
        jnp.zeros_like(basis) if basis_acceleration is None else basis_acceleration
    )
    eye = jnp.eye(6, dtype=omega.dtype)
    omega_dot = basis @ qd
    omega_ddot = basis @ qdd + basis_dot @ qd
    g, T, Td, deta_domega, dT_omega_ddot_domega, dTd_omega_dot_domega = (
        _integrated_twist_derivative_blocks(
            omega,
            eye,
            omega_dot,
            omega_ddot,
            tangent_eps,
            pose_eps=eps,
        )
    )
    S = T @ basis
    Sd = Td @ basis + T @ basis_dot
    deta_dq = deta_domega @ basis + T @ basis_dot
    detad_dq = (
        (dT_omega_ddot_domega + dTd_omega_dot_domega) @ basis
        + (Td + deta_domega) @ basis_dot
        + T @ basis_acceleration
    )
    if q_directions is not None:
        deta_dq = deta_dq @ q_directions
        detad_dq = detad_dq @ q_directions
    return g, S, Sd, deta_dq, detad_dq


def motion_subspace_wrench_jacobian(
    omega: Array,
    basis: Array,
    wrench: Array,
    eps: float | Array,
    *,
    hessian_factors: tuple[float | Array, Array, Array] | None = None,
    q_directions: Array | None = None,
) -> Array:
    """Differentiate the generalized effort ``S(q).T @ wrench``.

    Here ``S = J_l(omega) @ basis``. The wrench is held fixed in the proximal
    spatial frame. Optional directions are contracted inside the analytical
    expressions without materializing the square configuration Jacobian.

    Args:
        omega: Integrated twist, shape ``(6,)``, including any interval scaling.
        basis: Coordinate Jacobian ``d(omega)/dq``, shape ``(6, n)``.
        wrench: Proximal spatial wrench ``[moment, force]``, shape ``(6,)``.
        eps: Minimum small-angle threshold for dtype-aware SE(3) coefficients.
        hessian_factors: Optional tuple ``(c, B1, B2)`` for an increment whose
            quadratic term is ``c * [xi1(q), xi2(q)]``, where the bracket is
            the se(3) Lie bracket. The twist fields ``xi1`` and ``xi2`` are
            affine in configuration, with coordinate Jacobians ``B1, B2`` of
            shape ``(6, n)``. The scalar ``c`` includes integration scaling.
            These factors supply the changing-basis contribution without forming
            a rank-three Hessian. Omit when ``basis`` is constant.
        q_directions: Optional configuration directions, shape ``(n, k)``.

    Returns:
        Configuration Jacobian of projected effort, shape ``(n, n)``, or its
        product with ``q_directions``, shape ``(n, k)``. Rows index generalized
        effort; columns index configuration coordinates or directions.
    """
    wrench_jacobian = _integrated_wrench_projection_jacobian(
        omega, basis, wrench, eps, q_directions
    )
    if hessian_factors is None:
        return wrench_jacobian
    comm_coeff, B_Z1, B_Z2 = hessian_factors
    tangent_wrench = se3.left_jacobian(omega, eps=eps).T @ wrench
    coadjoint_wrench = se3.coadjoint_bar(tangent_wrench)
    B_Z1_directions = B_Z1 if q_directions is None else B_Z1 @ q_directions
    B_Z2_directions = B_Z2 if q_directions is None else B_Z2 @ q_directions
    return wrench_jacobian + comm_coeff * (
        B_Z1.T @ coadjoint_wrench @ B_Z2_directions
        + B_Z2.T @ coadjoint_wrench.T @ B_Z1_directions
    )


def _integrated_twist_derivative_blocks(
    omega, basis, omega_dot, omega_ddot, eps, q_directions=None, *, pose_eps=None
) -> tuple[Array, ...]:
    """Evaluate tangent-map derivative blocks with a fixed coordinate map.

    Args:
        omega: Integrated twist, shape ``(6,)``.
        basis: Fixed coordinate map, shape ``(6, n)``.
        omega_dot: Integrated-twist velocity, shape ``(6,)``.
        omega_ddot: Integrated-twist acceleration, shape ``(6,)``.
        eps: Minimum threshold for dtype-aware tangent-map coefficient series.
        q_directions: Optional coordinate directions, shape ``(n, k)``.
        pose_eps: Optional exponential threshold; defaults to ``eps``.

    Returns:
        Tuple ``(g, S, Sd, velocity_q, acceleration_q, convective_q)``.
        The pose has shape ``(4, 4)`` and ``S, Sd`` have shape ``(6, n)``.
        The last three blocks differentiate ``T @ omega_dot``,
        ``T @ omega_ddot``, and ``Td @ omega_dot`` through ``omega`` while
        holding the twist rates fixed. Their shapes are ``(6, n)`` or
        ``(6, k)`` when contracted with ``q_directions``. The caller adds
        changing-basis contributions for quadratic integrated twists.
    """

    # Coefficient derivatives are with respect to x = ||omega[:3]||**2.
    # Using x avoids divisions by the rotation angle, including at zero.
    angle_sq = jnp.dot(omega[:3], omega[:3])
    angle_sq_rate = 2.0 * jnp.dot(omega[:3], omega_dot[:3])
    coefficients, coefficient_x_derivatives, coefficient_x_second_derivatives = (
        se3._left_jacobian_coefficients_with_x_derivatives(angle_sq, eps)
    )

    ad_omega = se3.small_adjoint(omega)
    ad_omega_p2 = ad_omega @ ad_omega
    ad_omega_p3 = ad_omega_p2 @ ad_omega
    ad_omega_p4 = ad_omega_p3 @ ad_omega
    ad_omega_p = jnp.stack((ad_omega, ad_omega_p2, ad_omega_p3, ad_omega_p4))

    ad_omega_dot = se3.small_adjoint(omega_dot)
    ad_omega_p2d = ad_omega_dot @ ad_omega + ad_omega @ ad_omega_dot
    ad_omega_p3d = ad_omega_p2d @ ad_omega + ad_omega_p2 @ ad_omega_dot
    ad_omega_p4d = ad_omega_p3d @ ad_omega + ad_omega_p3 @ ad_omega_dot
    ad_omega_pd = jnp.stack((ad_omega_dot, ad_omega_p2d, ad_omega_p3d, ad_omega_p4d))

    identity = jnp.eye(6, dtype=omega.dtype)
    g = se3.exp(omega, eps=eps if pose_eps is None else pose_eps)
    T = identity + sum(coefficients[r] * ad_omega_p[r] for r in range(4))
    Td = sum(
        coefficient_x_derivatives[r] * angle_sq_rate * ad_omega_p[r]
        + coefficients[r] * ad_omega_pd[r]
        for r in range(4)
    )
    S = T @ basis
    Sd = Td @ basis
    Z_derivative = basis if q_directions is None else basis @ q_directions
    angle_sq_directions = 2.0 * (omega[:3] @ Z_derivative[:3])
    angle_sq_rate_directions = 2.0 * (omega_dot[:3] @ Z_derivative[:3])

    def _adjoint_power_or_eye(k: int) -> Array:
        return identity if k < 0 else ad_omega_p[k]

    def _sum_terms(terms) -> Array:
        return jnp.sum(jnp.stack(terms), axis=0)

    dSdq_qd_terms = []
    dSdq_qdd_terms = []
    dSddq_qd_terms = []
    for r in range(4):
        adjr = ad_omega_p[r]
        adjrd = ad_omega_pd[r]

        dSdq_qd_terms.append(
            coefficient_x_derivatives[r]
            * jnp.outer(
                adjr @ omega_dot,
                angle_sq_directions,
            )
        )

        dSdq_qdd_terms.append(
            coefficient_x_derivatives[r]
            * jnp.outer(
                adjr @ omega_ddot,
                angle_sq_directions,
            )
        )

        term1 = jnp.outer(
            (
                coefficient_x_second_derivatives[r] * angle_sq_rate * adjr
                + coefficient_x_derivatives[r] * adjrd
            )
            @ omega_dot,
            angle_sq_directions,
        )
        term2 = coefficient_x_derivatives[r] * jnp.outer(
            adjr @ omega_dot,
            angle_sq_rate_directions,
        )

        dSddq_qd_terms.extend([term1, term2])
        for u in range(1, r + 2):
            ad_omega_p1 = _adjoint_power_or_eye(u - 2)
            ad_omega_p2 = _adjoint_power_or_eye(r - u)

            dSdq_qd_terms.append(
                -coefficients[r]
                * (
                    ad_omega_p1
                    @ se3.small_adjoint(ad_omega_p2 @ omega_dot)
                    @ Z_derivative
                )
            )
            dSdq_qdd_terms.append(
                -coefficients[r]
                * (
                    ad_omega_p1
                    @ se3.small_adjoint(ad_omega_p2 @ omega_ddot)
                    @ Z_derivative
                )
            )
            dSddq_qd_terms.append(
                -coefficient_x_derivatives[r]
                * angle_sq_rate
                * (
                    ad_omega_p1
                    @ se3.small_adjoint(ad_omega_p2 @ omega_dot)
                    @ Z_derivative
                )
            )

            for p in range(1, u):
                ad_omega_p3 = _adjoint_power_or_eye(p - 2)
                ad_omega_p4 = _adjoint_power_or_eye(u - p - 2)

                dSddq_qd_terms.append(
                    -coefficients[r]
                    * (
                        ad_omega_p3
                        @ se3.small_adjoint(
                            ad_omega_p4 @ ad_omega_pd[0] @ ad_omega_p2 @ omega_dot
                        )
                        @ Z_derivative
                    )
                )

            for p in range(1, r - u + 2):
                ad_omega_p3 = _adjoint_power_or_eye(p - 2)
                ad_omega_p4 = _adjoint_power_or_eye(r - u - p)

                dSddq_qd_terms.append(
                    -coefficients[r]
                    * (
                        ad_omega_p1
                        @ ad_omega_pd[0]
                        @ ad_omega_p3
                        @ se3.small_adjoint(ad_omega_p4 @ omega_dot)
                        @ Z_derivative
                    )
                )

    dSdq_qd = _sum_terms(dSdq_qd_terms)
    dSdq_qdd = _sum_terms(dSdq_qdd_terms)
    dSddq_qd = _sum_terms(dSddq_qd_terms)

    return (g, S, Sd, dSdq_qd, dSdq_qdd, dSddq_qd)


def _integrated_wrench_projection_jacobian(
    omega, basis, wrench, eps, q_directions=None
) -> Array:
    """Contract the tangent-map derivative with a fixed basis and wrench.

    Args:
        omega: Integrated twist, shape ``(6,)``.
        basis: Fixed coordinate map, shape ``(6, n)``.
        wrench: Proximal spatial wrench, shape ``(6,)``.
        eps: Minimum threshold for dtype-aware tangent-map coefficient series.
        q_directions: Optional coordinate directions, shape ``(n, k)``.

    Returns:
        Derivative of ``(J_l(omega) @ basis).T @ wrench`` through ``omega``,
        shape ``(n, n)`` or ``(n, k)`` when directions are supplied.
    """
    direction_twists = basis if q_directions is None else basis @ q_directions
    angle_sq = jnp.dot(omega[:3], omega[:3])
    coefficients, coefficient_x_derivatives = (
        se3._left_jacobian_coefficients_and_x_derivatives(angle_sq, eps)
    )

    ad_omega = se3.small_adjoint(omega)
    ad_omega_p2 = ad_omega @ ad_omega
    ad_omega_p3 = ad_omega_p2 @ ad_omega
    ad_omega_p4 = ad_omega_p3 @ ad_omega
    ad_omega_p = jnp.stack((ad_omega, ad_omega_p2, ad_omega_p3, ad_omega_p4))
    identity = jnp.eye(6, dtype=omega.dtype)

    def adjoint_power_or_eye(power: int) -> Array:
        return identity if power < 0 else ad_omega_p[power]

    def contracted_adjoint_term(adj1: Array, adj2: Array) -> Array:
        coordinate_twists = adj2 @ basis
        transported_wrench = adj1.T @ wrench
        coadjoint_actions = vmap(
            se3.coadjoint_action,
            in_axes=(1, None),
            out_axes=1,
        )(coordinate_twists, transported_wrench)
        return coadjoint_actions.T @ direction_twists

    angle_sq_directions = 2.0 * (omega[:3] @ direction_twists[:3, :])

    result = jnp.zeros((basis.shape[1], direction_twists.shape[1]), dtype=omega.dtype)
    for r in range(4):
        directional_coefficients = wrench @ ad_omega_p[r] @ basis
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
