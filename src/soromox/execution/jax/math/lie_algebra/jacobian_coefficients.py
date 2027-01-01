"""Stable JAX coefficients for SO(3) and SE(3) exponentials."""

import jax.numpy as jnp
from jax import Array

from soromox.autodiff import strict_singularities_enabled
from soromox.utils.lie_algebra import _jacobian_series as series_data

from ..polynomials import horner


def forward_left_jacobian_series_threshold(dtype: jnp.dtype) -> Array:
    """Return the dtype-aware cutoff for forward left-Jacobian coefficients.

    For an input dtype with machine epsilon ``u``, the cutoff is ``u**(1/12)``.
    The subtraction-based forward closed forms have Hessian roundoff of order
    ``O(u / theta**4)`` near zero. The series retained in this module have
    Hessian truncation error ``O(theta**8)``; balancing the two errors gives
    ``theta**12 ~= u``.

    Args:
        dtype: Real floating-point dtype for which to construct the cutoff.

    Returns:
        Scalar array of the requested dtype containing ``u**(1/12)``.

    Notes:
        Callers may request a larger cutoff through their ``eps`` argument,
        but never a smaller dtype-aware cutoff.
    """
    return jnp.asarray(jnp.finfo(dtype).eps ** (1.0 / 12.0), dtype=dtype)


def _forward_series_cutoff(theta: Array, eps: float | Array) -> tuple[Array, Array]:
    """Prepare stable branch arguments for a forward scalar coefficient.

    The effective cutoff is
    ``max(abs(eps), forward_left_jacobian_series_threshold(theta.dtype))``.
    Values selected for the Taylor branch are replaced by one before the
    closed-form quotient is evaluated. This sanitization matters under
    ``vmap`` and other transformations that lower scalar conditionals to
    select operations and may evaluate both operands.

    Args:
        theta: Scalar rotation angle.
        eps: User-requested minimum small-angle threshold. Its sign is ignored.

    Returns:
        Tuple ``(use_series, theta_safe)``. ``use_series`` is a scalar Boolean
        array, and ``theta_safe`` equals ``theta`` outside the series region and
        one inside it.
    """
    eps_arr = jnp.abs(jnp.asarray(eps, dtype=theta.dtype))
    threshold = jnp.maximum(
        eps_arr, forward_left_jacobian_series_threshold(theta.dtype)
    )
    use_series = jnp.abs(theta) <= threshold
    theta_safe = jnp.where(use_series, jnp.ones_like(theta), theta)
    return use_series, theta_safe


def sine_over_angle(theta: Array, eps: float | Array = 0.0) -> Array:
    r"""Evaluate the analytic sinc coefficient with stable derivatives.

    The coefficient is

    .. math::

        \operatorname{sinc}(\theta) = \frac{\sin\theta}{\theta}.

    Near zero it is evaluated with the even Taylor polynomial

    .. math::

        1 - \frac{\theta^2}{3!} + \frac{\theta^4}{5!}
        - \frac{\theta^6}{7!} + \frac{\theta^8}{9!}.

    Args:
        theta: Scalar rotation angle. Positive and negative values are
            supported and produce the same coefficient.
        eps: User-requested minimum series cutoff. The effective cutoff is the
            maximum of ``abs(eps)`` and the dtype-aware forward cutoff.

    Returns:
        Scalar array with the continuous value one at ``theta == 0`` in the
        default mode.

    Notes:
        In :func:`soromox.autodiff.strict_singularities_mode`, the raw quotient
        is returned and therefore produces a non-finite value at zero. Outside
        strict mode the closed-form input is sanitized before branch selection,
        keeping values, Jacobians, and Hessians finite under JAX transforms.
    """
    theta = jnp.asarray(theta)
    if strict_singularities_enabled():
        return jnp.sin(theta) / theta

    theta_sq = theta**2
    series = horner(theta_sq, series_data.FORWARD[0][:5])
    use_series, theta_safe = _forward_series_cutoff(theta, eps)
    closed = jnp.sin(theta_safe) / theta_safe
    return jnp.where(use_series, series, closed)


def one_minus_cosine_over_angle_squared(
    theta: Array, eps: float | Array = 0.0
) -> Array:
    r"""Evaluate the analytic cosc coefficient with stable derivatives.

    The coefficient is

    .. math::

        \operatorname{cosc}(\theta)
        = \frac{1 - \cos\theta}{\theta^2},

    with Taylor polynomial

    .. math::

        \frac{1}{2!} - \frac{\theta^2}{4!}
        + \frac{\theta^4}{6!} - \frac{\theta^6}{8!}
        + \frac{\theta^8}{10!}

    in the small-angle region. This coefficient multiplies the squared skew
    matrix in Rodrigues' formula and the first skew term of the ``SE(3)`` left
    Jacobian.

    Args:
        theta: Scalar rotation angle.
        eps: User-requested minimum series cutoff. The dtype-aware forward
            cutoff remains a lower bound.

    Returns:
        Scalar array with the continuous value ``1 / 2`` at zero in default
        mode.

    Notes:
        Strict-singularity mode evaluates the unsanitized quotient, exposing
        its removable ``0 / 0`` form at zero for diagnostics.
    """
    theta = jnp.asarray(theta)
    if strict_singularities_enabled():
        return (1.0 - jnp.cos(theta)) / theta**2

    theta_sq = theta**2
    series = horner(theta_sq, series_data.FORWARD[1][:5])
    use_series, theta_safe = _forward_series_cutoff(theta, eps)
    closed = (1.0 - jnp.cos(theta_safe)) / theta_safe**2
    return jnp.where(use_series, series, closed)


def angle_minus_sine_over_angle_cubed(theta: Array, eps: float | Array = 0.0) -> Array:
    r"""Evaluate the cubic forward-Jacobian coefficient stably.

    The coefficient is

    .. math::

        \operatorname{tanc}(\theta)
        = \frac{\theta - \sin\theta}{\theta^3},

    with Taylor polynomial

    .. math::

        \frac{1}{3!} - \frac{\theta^2}{5!}
        + \frac{\theta^4}{7!} - \frac{\theta^6}{9!}
        + \frac{\theta^8}{11!}.

    It is used as the quadratic-skew coefficient of the ``SE(3)`` forward left
    Jacobian.

    Args:
        theta: Scalar rotation angle.
        eps: User-requested minimum series cutoff. The dtype-aware forward
            cutoff remains a lower bound.

    Returns:
        Scalar array with the continuous value ``1 / 6`` at zero in default
        mode.

    Notes:
        Strict-singularity mode returns the raw quotient and intentionally
        exposes the removable singularity at zero.
    """
    theta = jnp.asarray(theta)
    if strict_singularities_enabled():
        return (theta - jnp.sin(theta)) / theta**3

    theta_sq = theta**2
    series = horner(theta_sq, series_data.FORWARD[2][:5])
    use_series, theta_safe = _forward_series_cutoff(theta, eps)
    closed = (theta_safe - jnp.sin(theta_safe)) / theta_safe**3
    return jnp.where(use_series, series, closed)


def translation_coefficients(angle_squared: Array) -> tuple[Array, ...]:
    """Evaluate cosc and tanc and their first two squared angle derivatives.

    Args:
        angle_squared: Squared norm of a rotation vector.

    Returns:
        Pairs of values, slopes and curvatures. The series avoids cancellation
        in the second derivative and remains differentiable at the origin.
    """
    x = angle_squared
    small = x < 1
    safe = jnp.where(small, 1, x)
    angle = jnp.sqrt(safe)
    sinc = jnp.sin(angle) / angle
    b = (1 - jnp.cos(angle)) / safe
    c = (1 - sinc) / safe
    db = (sinc - 2 * b) / (2 * safe)
    dc = (b - 3 * c) / (2 * safe)
    ddb = ((c - b) / 2 - 4 * db) / (2 * safe)
    ddc = (db - 5 * dc) / (2 * safe)
    tables = (series_data.FORWARD, series_data.FORWARD_D1, series_data.FORWARD_D2)
    series = (
        horner(jnp.where(small, x, 0), table[index][:9])
        for table in tables
        for index in (1, 2)
    )
    return tuple(
        jnp.where(small, value, regular)
        for value, regular in zip(series, (b, c, db, dc, ddb, ddc), strict=True)
    )


def planar_coefficients(angle: Array) -> tuple[Array, ...]:
    """Evaluate the two planar translation coefficients and angle derivatives.

    Args:
        angle: Signed planar rotation in radians.

    Returns:
        Values, slopes and curvatures of sinc and (1 - cos(angle)) / angle.
    """
    small = jnp.abs(angle) <= forward_left_jacobian_series_threshold(angle.dtype)
    t = jnp.where(small, 1, angle)
    a = sine_over_angle(angle)
    b = 0.5 * angle * sine_over_angle(0.5 * angle) ** 2
    da = (jnp.cos(t) - a) / t
    db = a - b / t
    dda = -a - 2 * da / t
    ddb = (jnp.cos(t) - 2 * db) / t
    x = jnp.where(small, angle, 0)
    a1, b1 = (horner(x * x, row[:6]) for row in series_data.FORWARD_D1[:2])
    a2, b2 = (horner(x * x, row[:6]) for row in series_data.FORWARD_D2[:2])
    return (
        a,
        b,
        jnp.where(small, 2 * x * a1, da),
        jnp.where(
            small, horner(x * x, series_data.FORWARD[1][:6]) + 2 * x * x * b1, db
        ),
        jnp.where(small, 2 * a1 + 4 * x * x * a2, dda),
        jnp.where(small, 6 * x * b1 + 4 * x**3 * b2, ddb),
    )
