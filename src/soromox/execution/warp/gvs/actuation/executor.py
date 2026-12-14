"""JAX-facing batched Warp executor for GVS threadlike actuation."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from soromox.execution.warp.gvs.actuation.operands import (
    GVSThreadlikeOperands,
    GVSThreadlikeShapes,
)
from soromox.execution.warp.gvs.actuation.threadlike import (
    gvs_threadlike_actuation_force,
    gvs_threadlike_actuation_matrix,
    parameterized_threadlike_force,
    parameterized_threadlike_matrix,
)


def _common(operands: GVSThreadlikeOperands, q_internal: Array) -> tuple:
    """Return ordered inputs shared by GVS matrix and force callables."""
    routing = operands.routing
    return (
        q_internal,
        operands.link_local_to_global,
        operands.link_global_to_local,
        operands.link_basis,
        operands.reference_strain,
        operands.physical_points,
        operands.integration_weights,
        routing.intercepts,
        routing.slopes,
        routing.start_segments,
        routing.end_segments,
        routing.coordinate_scales,
        jnp.asarray([operands.global_eps], dtype=jnp.float64),
    )


def execute_actuation_matrix(
    operands: GVSThreadlikeOperands, q_internal: Array
) -> Array:
    """Return a canonical batched GVS actuation matrix with shape ``(E,D,A)``.

    Args:
        operands: Kernel-independent arrays and layout metadata for native execution.
        q_internal: Internal configuration in the model’s coordinate order.

    Returns:
        Batched generalized force-to-control matrices.
    """
    shapes = GVSThreadlikeShapes.from_operands(operands, batch_size=q_internal.shape[0])
    field = operands.strain_parameterization
    if field is not None:
        return parameterized_threadlike_matrix(
            *_common(operands, q_internal),
            field.kinds,
            field.coordinates,
            field.basis,
            field.weights,
            operands.normalized_points,
            operands.segment_lengths,
            int(field.angular_scaling),
            output_dims=shapes.matrix_outputs(),
        )[-1]
    return gvs_threadlike_actuation_matrix(
        *_common(operands, q_internal), output_dims=shapes.matrix_outputs()
    )[-1]


def execute_actuation_force(
    operands: GVSThreadlikeOperands, q_internal: Array, controls: Array
) -> Array:
    """Return a canonical batched GVS fused force with shape ``(E,D)``.

    Args:
        operands: Kernel-independent arrays and layout metadata for native execution.
        q_internal: Internal configuration in the model’s coordinate order.
        controls: Actuator input values with the same leading batch dimension as
            configuration.

    Returns:
        Batched generalized actuator force vectors.
    """
    shapes = GVSThreadlikeShapes.from_operands(operands, batch_size=q_internal.shape[0])
    common = _common(operands, q_internal)
    field = operands.strain_parameterization
    if field is not None:
        return parameterized_threadlike_force(
            common[0],
            controls,
            *common[1:],
            field.kinds,
            field.coordinates,
            field.basis,
            field.weights,
            operands.normalized_points,
            operands.segment_lengths,
            int(field.angular_scaling),
            output_dims=shapes.force_outputs(),
        )[-1]
    return gvs_threadlike_actuation_force(
        common[0], controls, *common[1:], output_dims=shapes.force_outputs()
    )[-1]


__all__ = ["execute_actuation_force", "execute_actuation_matrix"]
