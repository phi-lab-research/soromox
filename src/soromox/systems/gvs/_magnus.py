"""Two-point Magnus algebra for cached and configuration-dependent strain samples."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array, nn, vmap

from soromox.utils.lie_algebra import se3


class MagnusLinearization(NamedTuple):
    twist: Array
    jacobian: Array


class MagnusMotion(NamedTuple):
    twist: Array
    jacobian: Array
    twist_rate: Array
    acceleration_bias: Array


def magnus_value(physical_cell_length, strain_1, strain_2):
    """Fourth-order two-point Magnus twist, shape ``(6,)``.

    Args:
        physical_cell_length: Physical integration interval length in metres.
        strain_1: Physical angular-first strain at the first Magnus node, shape
            ``(6,)``.
        strain_2: Physical angular-first strain at the second Magnus node, shape
            ``(6,)``.

    Returns:
        Fourth-order two-point Magnus twist, shape ``(6,)``.
    """
    h = physical_cell_length
    return h / 2 * (strain_1 + strain_2) + jnp.sqrt(3.0) * h**2 / 12 * (
        se3.small_adjoint(strain_1) @ strain_2
    )


def magnus_linearization(physical_cell_length, sample_1, sample_2):
    """Integrated twist and its coordinate Jacobian, shapes ``(6,)`` and ``(6, n)``.

    Args:
        physical_cell_length: Physical integration interval length in metres.
        sample_1: Strain value and derivative operands at the first Magnus node.
        sample_2: Strain value and derivative operands at the second Magnus node.

    Returns:
        Integrated twist and its coordinate Jacobian, shapes ``(6,)`` and ``(6, n)``.
    """
    h = physical_cell_length
    x, y = sample_1.strain, sample_2.strain
    g1, g2 = sample_1.jacobian, sample_2.jacobian
    jacobian = h / 2 * (g1 + g2) + jnp.sqrt(3.0) * h**2 / 12 * (
        se3.small_adjoint(x) @ g2 - se3.small_adjoint(y) @ g1
    )
    return MagnusLinearization(magnus_value(h, x, y), jacobian)


def magnus_motion(physical_cell_length, sample_1, sample_2, qd_link):
    """Twist, coordinate Jacobian, rate, and bias at zero coordinate acceleration.

    Args:
        physical_cell_length: Physical integration interval length in metres.
        sample_1: Strain value and derivative operands at the first Magnus node.
        sample_2: Strain value and derivative operands at the second Magnus node.
        qd_link: Link coordinate rates, shape ``(n,)``.

    Returns:
        Integrated twist, coordinate Jacobian, twist rate, and contracted acceleration
        bias.
    """
    h = physical_cell_length
    twist, jacobian = magnus_linearization(h, sample_1, sample_2)
    x, g1, gd1 = sample_1
    y, g2, gd2 = sample_2
    jacobian_rate = h / 2 * (gd1 + gd2) + jnp.sqrt(3.0) * h**2 / 12 * (
        se3.small_adjoint(g1 @ qd_link) @ g2
        + se3.small_adjoint(x) @ gd2
        - se3.small_adjoint(g2 @ qd_link) @ g1
        - se3.small_adjoint(y) @ gd1
    )
    return MagnusMotion(twist, jacobian, jacobian @ qd_link, jacobian_rate @ qd_link)


def magnus_kinematics(physical_cell_length, sample_1, sample_2):
    """Local dynamics operators without constructing a Jacobian-rate matrix.

    Args:
        physical_cell_length: Physical integration interval length in metres.
        sample_1: Strain value and derivative operands at the first Magnus node.
        sample_2: Strain value and derivative operands at the second Magnus node.

    Returns:
        Integrated twist, Jacobian, velocity, and acceleration bias without a dense
        Jacobian-rate matrix.
    """
    h = physical_cell_length
    x, g1, xv, xa = sample_1
    y, g2, yv, ya = sample_2
    action = se3.small_adjoint_action
    coefficient = jnp.sqrt(3.0) * h**2 / 12
    # Apply the sparse Lie bracket directly to each column, avoiding dense
    # 6-by-6 adjoint matrices and their matrix products at every sample.
    columns = vmap(action, in_axes=(None, 1), out_axes=1)
    twist = h / 2 * (x + y) + coefficient * action(x, y)
    jacobian = h / 2 * (g1 + g2) + coefficient * (columns(x, g2) - columns(y, g1))
    velocity = h / 2 * (xv + yv) + coefficient * (action(xv, y) + action(x, yv))
    bias = h / 2 * (xa + ya) + coefficient * (
        action(xa, y) + 2 * action(xv, yv) + action(x, ya)
    )
    return MagnusMotion(twist, jacobian, velocity, bias)


def fixed_basis_kinematics(
    physical_cell_length,
    q_link,
    qd_link,
    basis_rows,
    values_1,
    values_2,
    reference_1,
    reference_2,
):
    """Contract fixed-basis cell motion using cached, compact strain samples.

    Each active coordinate column affects one strain component. The fixed basis
    has zero strain acceleration at zero coordinate acceleration; the Magnus
    commutator still contributes twice the bracket of the two strain rates.

    Args:
        physical_cell_length: Physical integration interval length in metres.
        q_link: Padded link coordinates, shape ``(n,)``.
        qd_link: Padded link coordinate rates, shape ``(n,)``.
        basis_rows: Strain row per column, shape ``(n,)``; ``-1`` marks padding.
        values_1: Cached, length-scaled basis values at the first node, shape ``(n,)``.
        values_2: Cached, length-scaled basis values at the second node, shape ``(n,)``.
        reference_1: Physical reference strain at the first node, shape ``(6,)``.
        reference_2: Physical reference strain at the second node, shape ``(6,)``.

    Returns:
        Integrated twist, coordinate Jacobian, twist rate, and acceleration bias,
        with shapes ``(6,)``, ``(6, n)``, ``(6,)``, and ``(6,)``.
    """
    active = basis_rows >= 0
    rows = jnp.maximum(basis_rows, 0)
    first = jnp.where(active, values_1, 0.0)
    second = jnp.where(active, values_2, 0.0)
    selectors = nn.one_hot(rows, 6, dtype=q_link.dtype).T * active[None, :]
    x = selectors @ (first * q_link) + reference_1
    y = selectors @ (second * q_link) + reference_2
    xv = selectors @ (first * qd_link)
    yv = selectors @ (second * qd_link)
    h = physical_cell_length
    coefficient = jnp.sqrt(3.0) * h**2 / 12
    action = se3.small_adjoint_action
    twist = h / 2 * (x + y) + coefficient * action(x, y)
    jacobian = h / 2 * selectors * (first + second)[None, :] + coefficient * (
        se3.small_adjoint(x)[:, rows] * second[None, :]
        - se3.small_adjoint(y)[:, rows] * first[None, :]
    )
    rate = jacobian @ qd_link
    bias = 2 * coefficient * action(xv, yv)
    return MagnusMotion(twist, jacobian, rate, bias)


def magnus_operators_jvp(h, sample_1, sample_2, direction_1, direction_2, qd, dqd):
    """Twist, Jacobian, Jacobian rate and directions, at fixed physical cell length.

    Args:
        h: Physical integration interval length in metres.
        sample_1: Strain value and derivative operands at the first Magnus node.
        sample_2: Strain value and derivative operands at the second Magnus node.
        direction_1: Directional changes of the first nodal sample operands.
        direction_2: Directional changes of the second nodal sample operands.
        qd: Generalized velocities corresponding to the configuration.
        dqd: Velocity direction with the same shape as ``qd``.

    Returns:
        Twist/Jacobian/Jacobian-rate tuple and its matching directional derivative
        tuple.
    """
    x, g1, gd1 = sample_1
    y, g2, gd2 = sample_2
    dx, dg1, dgd1 = direction_1
    dy, dg2, dgd2 = direction_2
    coefficient = jnp.sqrt(3.0) * h**2 / 12
    ad = se3.small_adjoint
    twist, basis = magnus_linearization(h, sample_1, sample_2)
    dtwist = h / 2 * (dx + dy) + coefficient * (ad(dx) @ y + ad(x) @ dy)
    dbasis = h / 2 * (dg1 + dg2) + coefficient * (
        ad(dx) @ g2 + ad(x) @ dg2 - ad(dy) @ g1 - ad(y) @ dg1
    )
    xv, yv = g1 @ qd, g2 @ qd
    dxv, dyv = dg1 @ qd + g1 @ dqd, dg2 @ qd + g2 @ dqd
    rate = h / 2 * (gd1 + gd2) + coefficient * (
        ad(xv) @ g2 + ad(x) @ gd2 - ad(yv) @ g1 - ad(y) @ gd1
    )
    drate = h / 2 * (dgd1 + dgd2) + coefficient * (
        ad(dxv) @ g2
        + ad(xv) @ dg2
        + ad(dx) @ gd2
        + ad(x) @ dgd2
        - ad(dyv) @ g1
        - ad(yv) @ dg1
        - ad(dy) @ gd1
        - ad(y) @ dgd1
    )
    return (twist, basis, rate), (dtwist, dbasis, drate)
