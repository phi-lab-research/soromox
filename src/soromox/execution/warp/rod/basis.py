# ruff: noqa: SIM109, UP018
"""Scalar basis functions of the normalized segment coordinate."""

import warp as wp

BASIS_FAMILY_MONOMIAL = wp.constant(0)
BASIS_FAMILY_LEGENDRE = wp.constant(1)
BASIS_FAMILY_CHEBYSHEV = wp.constant(2)
BASIS_FAMILY_FOURIER = wp.constant(3)
BASIS_FAMILY_GAUSSIAN = wp.constant(4)
BASIS_FAMILY_IMQ = wp.constant(5)


@wp.func
def _basis_slot_value(
    basis_family: int, s_normalized: wp.float64, order: int, slot: int
) -> wp.float64:
    """Evaluate one scalar basis slot at a normalized coordinate.

    Args:
        basis_family: Integer basis-family identifier.
        s_normalized: Normalized segment coordinate.
        order: Configured basis order.
        slot: Basis slot within one spatial row.

    Returns:
        Scalar basis value for polynomial, orthogonal, Fourier, Gaussian, or
        inverse-multiquadric families.
    """

    value = wp.float64(0.0)
    if basis_family == BASIS_FAMILY_MONOMIAL:
        value = wp.pow(s_normalized, wp.float64(slot))
    elif (
        basis_family == BASIS_FAMILY_LEGENDRE or basis_family == BASIS_FAMILY_CHEBYSHEV
    ):
        z = wp.float64(2.0) * s_normalized - wp.float64(1.0)
        previous = wp.float64(1.0)
        current = z
        if slot == 0:
            value = previous
        elif slot == 1:
            value = current
        else:
            n = int(1)
            while n < slot:
                next_value = wp.float64(0.0)
                if basis_family == BASIS_FAMILY_LEGENDRE:
                    nf = wp.float64(n)
                    next_value = (
                        (wp.float64(2.0) * nf + wp.float64(1.0)) * z * current
                        - nf * previous
                    ) / (nf + wp.float64(1.0))
                else:
                    next_value = wp.float64(2.0) * z * current - previous
                previous = current
                current = next_value
                n += 1
            value = current
    elif basis_family == BASIS_FAMILY_FOURIER:
        if slot == 0:
            value = wp.float64(1.0)
        else:
            mode = (slot + 1) // 2
            angle = (
                wp.float64(2.0) * wp.float64(wp.pi) * wp.float64(mode) * s_normalized
            )
            if slot % 2 == 1:
                value = wp.cos(angle)
            else:
                value = wp.sin(angle)
    elif basis_family == BASIS_FAMILY_GAUSSIAN or basis_family == BASIS_FAMILY_IMQ:
        order_safe = wp.max(order, 1)
        center = wp.float64(slot) / wp.float64(order_safe)
        delta = s_normalized - center
        if order == 0:
            if slot == 0:
                value = wp.float64(1.0)
        elif basis_family == BASIS_FAMILY_GAUSSIAN:
            c = (
                wp.float64(2.0)
                * wp.sqrt(wp.log(wp.float64(2.0)))
                * wp.float64(order_safe)
            )
            value = wp.exp(-delta * delta * c * c)
        else:
            c = wp.float64(2.0) * wp.sqrt(wp.float64(3.0)) * wp.float64(order_safe)
            value = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + delta * delta * c * c)
    return value
