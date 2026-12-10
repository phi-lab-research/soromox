"""JAX strain sampling and local differential actions."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from soromox.autodiff import custom_jvp_enabled

from .strain_parameterization import FixedBasisStrainParameterization
from .strain_parameterization._derivatives import increment_jvp, increment_motion_jvp


class StrainLinearization(NamedTuple):
    strain: Array
    jacobian: Array


class StrainMotion(NamedTuple):
    strain: Array
    jacobian: Array
    jacobian_rate: Array


def strain_motion_jvp(
    parameterization,
    reference,
    s_normalized,
    q_link,
    qd_link,
    parameterization_direction,
    reference_direction,
    s_normalized_direction,
    q_link_direction,
    qd_link_direction,
    *,
    angular_scale=1.0,
    angular_scale_direction=0.0,
):
    """Physical strain motion and its local action, including sampling/scale changes."""
    values, directions = increment_motion_jvp(
        parameterization,
        s_normalized,
        q_link,
        qd_link,
        s_normalized_direction,
        q_link_direction,
        qd_link_direction,
        parameterization_direction,
    )
    directions = tuple(
        d.at[:3].set(angular_scale * d[:3] + angular_scale_direction * v[:3])
        for v, d in zip(values, directions, strict=True)
    )
    values = tuple(v.at[:3].multiply(angular_scale) for v in values)
    return (
        StrainMotion(values[0] + reference, *values[1:]),
        StrainMotion(directions[0] + reference_direction, *directions[1:]),
    )


def evaluate_strain(parameterization, reference, s_normalized, q, *, angular_scale=1.0):
    """Physical six-vector; reference is added once after increment scaling."""
    return _strain_value(parameterization, reference, s_normalized, q, angular_scale)


def _strain_primal(parameterization, reference, s_normalized, q, angular_scale):
    increment = parameterization.increment(s_normalized, q)
    if increment.shape != (6,):
        raise ValueError("A strain increment must have shape (6,).")
    return reference + increment.at[:3].multiply(angular_scale)


@eqx.filter_custom_jvp
def _strain_value(parameterization, reference, s_normalized, q, angular_scale):
    return _strain_primal(parameterization, reference, s_normalized, q, angular_scale)


@_strain_value.def_jvp
def _strain_value_jvp(primals, tangents):
    if not custom_jvp_enabled():
        return eqx.filter_jvp(_strain_primal, primals, tangents)
    field, reference, s, q, scale = primals
    dfield, dr, ds, dq, dscale = tangents
    dr = jnp.zeros_like(reference) if dr is None else dr
    ds = jnp.zeros_like(s) if ds is None else ds
    dq = jnp.zeros_like(q) if dq is None else dq
    dscale = 0.0 if dscale is None else dscale
    value, direction = increment_jvp(field, s, q, ds, dq, dfield)
    return (
        reference + value.at[:3].multiply(scale),
        dr + direction.at[:3].set(scale * direction[:3] + dscale * value[:3]),
    )


def linearize_strain(
    parameterization, reference, s_normalized, q, *, angular_scale=1.0
):
    """Value and true coordinate Jacobian, shape (6, local_coordinates)."""
    strain = evaluate_strain(
        parameterization, reference, s_normalized, q, angular_scale=angular_scale
    )
    if type(parameterization) is FixedBasisStrainParameterization:
        jacobian = parameterization.basis(s_normalized)
    elif custom_jvp_enabled():
        values, _ = increment_motion_jvp(
            parameterization,
            s_normalized,
            q,
            jnp.zeros_like(q),
            jnp.zeros_like(s_normalized),
            jnp.zeros_like(q),
            jnp.zeros_like(q),
        )
        jacobian = values[1]
    else:
        jacobian = jax.jacfwd(parameterization.increment, argnums=1)(s_normalized, q)
    return StrainLinearization(strain, jacobian.at[:3].multiply(angular_scale))


def evaluate_strain_motion(
    parameterization, reference, s_normalized, q_link, qd_link, *, angular_scale=1.0
):
    """Include DG(q_link)[qd_link], holding reference abscissa and length fixed."""
    if (
        type(parameterization) is not FixedBasisStrainParameterization
        and custom_jvp_enabled()
    ):
        return strain_motion_jvp(
            parameterization,
            reference,
            s_normalized,
            q_link,
            qd_link,
            None,
            jnp.zeros_like(reference),
            jnp.zeros_like(s_normalized),
            jnp.zeros_like(q_link),
            jnp.zeros_like(qd_link),
            angular_scale=angular_scale,
        )[0]
    value, jacobian = linearize_strain(
        parameterization, reference, s_normalized, q_link, angular_scale=angular_scale
    )
    if type(parameterization) is FixedBasisStrainParameterization:
        rate = jnp.zeros_like(jacobian)
    else:
        rate = jax.jvp(
            lambda q: (
                linearize_strain(
                    parameterization,
                    reference,
                    s_normalized,
                    q,
                    angular_scale=angular_scale,
                ).jacobian
            ),
            (q_link,),
            (qd_link,),
        )[1]
    return StrainMotion(value, jacobian, rate)


def strain_spatial_derivative(parameterization, s_normalized, q):
    """Increment derivative with respect to normalized reference abscissa."""
    s_normalized = jnp.asarray(s_normalized)
    if custom_jvp_enabled():
        return increment_jvp(
            parameterization,
            s_normalized,
            q,
            jnp.ones_like(s_normalized),
            jnp.zeros_like(q),
        )[1]
    return jax.jvp(
        lambda s: parameterization.increment(s, q),
        (s_normalized,),
        (jnp.ones_like(s_normalized),),
    )[1]
