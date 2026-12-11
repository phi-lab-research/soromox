"""JAX strain sampling and local differential actions."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from soromox.autodiff import custom_jvp_enabled

from .strain_parameterization import FixedBasisStrainParameterization
from .strain_parameterization._derivatives import (
    increment_jvp,
    increment_kinematics,
    increment_motion_jvp,
)
from .strain_parameterization._layout import parameterization_layout


class StrainLinearization(NamedTuple):
    strain: Array
    jacobian: Array


class StrainMotion(NamedTuple):
    strain: Array
    jacobian: Array
    jacobian_rate: Array


class StrainKinematics(NamedTuple):
    strain: Array
    jacobian: Array
    velocity: Array
    acceleration_bias: Array


def strain_kinematics(field, reference, s, q_link, qd_link, *, angular_scale=1.0):
    """Physical strain motion with the second derivative already contracted.

    Args:
        field: Strain parameterization with static coordinate layout and numeric leaves.
        reference: Physical reference strain, shape ``(6,)``, in angular-first order.
        s: Normalized reference-link abscissa in ``[0, 1]``.
        q_link: Active link coordinates in public parameterization order, shape
            ``(n,)``.
        qd_link: Link coordinate rates, shape ``(n,)``.
        angular_scale: Scale applied to the first three strain components; usually one
            or inverse link length.

    Returns:
        Physical strain, coordinate Jacobian, strain rate, and zero-acceleration bias.
    """
    values = increment_kinematics(field, s, q_link, qd_link)
    value, gradient, velocity, bias = (v.at[:3].multiply(angular_scale) for v in values)
    return StrainKinematics(reference + value, gradient, velocity, bias)


@eqx.filter_custom_jvp
def fixed_basis_at_cell_tip(model, segment_index, points, at_tip):
    """Reuse the last real cell's samples at an exact segment tip.

    The cache supplies values only. Derivatives follow the sampled basis as the
    abscissa moves, including mixed and higher derivatives at the endpoint.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        segment_index: Static zero-based segment index; omitted queries use the proximal
            boundary convention.
        points: Normalized reference-link sampling abscissae.
        at_tip: Whether the query is exactly at the selected segment endpoint.

    Returns:
        Two nodal basis matrices, using cached values at an exact tip.
    """
    last = model.structure.segments[segment_index].num_gauss_points
    return jax.lax.cond(
        at_tip,
        lambda: jnp.stack(
            (model.B_Z1[segment_index, last], model.B_Z2[segment_index, last])
        ),
        lambda: model._eval_B_segment(segment_index, points),
    )


@fixed_basis_at_cell_tip.def_jvp
def _fixed_basis_at_cell_tip_jvp(primals, tangents):
    """Nodal basis values and their abscissa directions, including endpoint derivatives.

    Args:
        primals: Primal arguments in the decorated function signature order.
        tangents: Corresponding tangent arguments; ``None`` denotes an inactive input.

    Returns:
        Nodal basis values and their abscissa directions, including endpoint
        derivatives.
    """
    model, segment_index, points, _ = primals
    _, _, dpoints, _ = tangents
    value = fixed_basis_at_cell_tip(*primals)
    # Fixed-basis families/orders are static. Physical parameters enter through
    # the sampling points or the angular scaling applied by the caller. Use the
    # basis derivative kernels so reverse mode need not transpose the legacy
    # value evaluators' dynamically bounded polynomial loops.
    direction = (
        jnp.zeros_like(value)
        if dpoints is None
        else model._eval_dB_segment(segment_index, points) * dpoints[:, None, None]
    )
    return value, direction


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
    """Physical strain motion and its local action, including sampling/scale changes.

    Args:
        parameterization: Executable strain-increment parameterization.
        reference: Physical reference strain, shape ``(6,)``, in angular-first order.
        s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.
        q_link: Active link coordinates in public parameterization order, shape
            ``(n,)``.
        qd_link: Link coordinate rates, shape ``(n,)``.
        parameterization_direction: Optional PyTree direction in the strain
            parameterization.
        reference_direction: Direction in the physical reference strain, shape ``(6,)``.
        s_normalized_direction: Direction in normalized link abscissa.
        q_link_direction: Direction in the active link coordinates, shape ``(n,)``.
        qd_link_direction: Direction in link coordinate rates, shape ``(n,)``.
        angular_scale: Scale applied to the first three strain components; usually one
            or inverse link length.
        angular_scale_direction: Direction in the angular strain scale.

    Returns:
        Physical strain/Jacobian/Jacobian-rate values and their matching directional
        changes.
    """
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
    """Physical six-vector; reference is added once after increment scaling.

    Args:
        parameterization: Executable strain-increment parameterization.
        reference: Physical reference strain, shape ``(6,)``, in angular-first order.
        s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        angular_scale: Scale applied to the first three strain components; usually one
            or inverse link length.

    Returns:
        Physical six-component strain including the reference strain and angular
        scaling.
    """
    return _strain_value(parameterization, reference, s_normalized, q, angular_scale)


def _strain_primal(parameterization, reference, s_normalized, q, angular_scale):
    """Physical six-component strain including reference strain.

    Args:
        parameterization: Executable strain-increment parameterization.
        reference: Physical reference strain, shape ``(6,)``, in angular-first order.
        s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        angular_scale: Scale applied to the first three strain components; usually one
            or inverse link length.

    Returns:
        Physical six-component strain including reference strain.
    """
    increment = parameterization.increment(s_normalized, q)
    if increment.shape != (6,):
        raise ValueError("A strain increment must have shape (6,).")
    return reference + increment.at[:3].multiply(angular_scale)


@eqx.filter_custom_jvp
def _strain_value(parameterization, reference, s_normalized, q, angular_scale):
    """Physical six-component strain with a custom directional rule.

    Args:
        parameterization: Executable strain-increment parameterization.
        reference: Physical reference strain, shape ``(6,)``, in angular-first order.
        s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        angular_scale: Scale applied to the first three strain components; usually one
            or inverse link length.

    Returns:
        Physical six-component strain with a custom directional rule.
    """
    return _strain_primal(parameterization, reference, s_normalized, q, angular_scale)


@_strain_value.def_jvp
def _strain_value_jvp(primals, tangents):
    """Physical strain value and its joint parameter, coordinate, and abscissa direction.

    Args:
        primals: Primal arguments in the decorated function signature order.
        tangents: Corresponding tangent arguments; ``None`` denotes an inactive input.

    Returns:
        Physical strain value and its joint parameter, coordinate, and abscissa
        direction.
    """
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
    """Value and true coordinate Jacobian, shape (6, local_coordinates).

    Args:
        parameterization: Executable strain-increment parameterization.
        reference: Physical reference strain, shape ``(6,)``, in angular-first order.
        s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        angular_scale: Scale applied to the first three strain components; usually one
            or inverse link length.

    Returns:
        Physical strain and its local coordinate Jacobian.
    """
    strain = evaluate_strain(
        parameterization, reference, s_normalized, q, angular_scale=angular_scale
    )
    if type(parameterization) is FixedBasisStrainParameterization:
        jacobian = parameterization.basis(s_normalized)
    else:
        jacobian = increment_kinematics(
            parameterization, s_normalized, q, jnp.zeros_like(q)
        )[1]
    return StrainLinearization(strain, jacobian.at[:3].multiply(angular_scale))


def evaluate_strain_motion(
    parameterization, reference, s_normalized, q_link, qd_link, *, angular_scale=1.0
):
    """Include DG(q_link)[qd_link], holding reference abscissa and length fixed.

    Args:
        parameterization: Executable strain-increment parameterization.
        reference: Physical reference strain, shape ``(6,)``, in angular-first order.
        s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.
        q_link: Active link coordinates in public parameterization order, shape
            ``(n,)``.
        qd_link: Link coordinate rates, shape ``(n,)``.
        angular_scale: Scale applied to the first three strain components; usually one
            or inverse link length.

    Returns:
        Physical strain, local coordinate Jacobian, and Jacobian time derivative.
    """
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
    """Increment derivative with respect to normalized reference abscissa.

    Args:
        parameterization: Executable strain-increment parameterization.
        s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.

    Returns:
        Derivative of the strain increment with respect to normalized abscissa.
    """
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


def map_strain_segments(function, arguments):
    """Evaluate segment-local sampling in batches of compatible layouts on GPU.

    Grouping uses only static layouts and array signatures. Numeric field
    parameters remain distinct, differentiable leaves. Results retain the input
    segment order. CPU evaluation keeps its existing per-segment compilation.

    Args:
        function: Operation accepting a strain parameterization followed by arrays.
        arguments: One tuple of operation arguments per segment.

    Returns:
        List of segment results in the same order as ``arguments``.
    """
    if jax.default_backend() == "cpu":
        return [function(*args) for args in arguments]
    groups = {}
    for index, (field, *arrays) in enumerate(arguments):
        key = (
            parameterization_layout(field),
            tuple((x.shape, x.dtype, x.weak_type) for x in arrays),
            tuple(x.weak_type for x in jax.tree.leaves(field)),
        )
        groups.setdefault(key, []).append(index)
    results = [None] * len(arguments)
    for indices in groups.values():
        if len(indices) == 1:
            index = indices[0]
            results[index] = function(*arguments[index])
            continue
        operands = jax.tree.map(
            lambda *values: jnp.stack(values), *(arguments[index] for index in indices)
        )
        values = jax.vmap(function)(*operands)
        for slot, index in enumerate(indices):
            results[index] = jax.tree.map(lambda value, slot=slot: value[slot], values)
    return results
