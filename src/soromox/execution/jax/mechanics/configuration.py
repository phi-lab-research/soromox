"""Generalized coordinate rates, displacements and tangent maps in JAX."""

import jax
import jax.numpy as jnp
from jax import Array

from ...arrays import State
from ..math.lie_algebra.so3 import skew
from ..math.rotations import normalize_quaternion, quaternion_product


def configuration_rate_matrix(q: Array) -> Array:
    """Assemble the free base coordinate rate map.

    Args:
        q: Stored configuration in one world.

    Returns:
        Matrix N mapping velocity to configuration rate.
    """
    rotation = 0.5 * jnp.vstack(
        (q[3] * jnp.eye(3, dtype=q.dtype) - skew(q[:3]), -q[:3])
    )
    return jnp.eye(q.size, q.size - 1, k=-1, dtype=q.dtype).at[:4, :3].set(rotation)


def apply_configuration_operation(
    q: Array, operand: Array, operation: str, *, has_free_root: bool, scale: float = 1.0
) -> Array:
    """Apply a coordinate or tangent operation to a batch of configurations.

    Args:
        q: Configuration rows.
        operand: Velocity, displacement, target configuration or tangent rows.
        operation: Rate, retraction, difference, normalization or tangent transformation.
        has_free_root: Whether the root stores a quaternion.
        scale: Multiplier for retraction increments.

    Returns:
        One row per world in stored coordinates for rate, retraction, normalization,
        lift and transposed projection, or in velocity order otherwise.

    Raises:
        ValueError: If the configuration operation is unknown.
    """
    if not has_free_root:
        if operation == "rate":
            return operand
        if operation == "difference":
            return operand - q
        if operation == "retract":
            return q + scale * operand
        raise ValueError(f"Unknown configuration operation {operation}")
    if operation == "rate":
        return jax.vmap(lambda x, v: configuration_rate_matrix(x) @ v)(q, operand)
    if operation in ("lift", "project", "lift_transpose", "project_transpose"):
        matrix = jax.vmap(configuration_rate_matrix)(q)
        if operation.startswith("project"):
            matrix = matrix.at[:, :4].multiply(
                (4 / jnp.sum(q[:, :4] ** 2, axis=1))[:, None, None]
            )
        if operation in ("project", "lift_transpose"):
            matrix = jnp.swapaxes(matrix, -2, -1)
        return jnp.einsum("wij,wj->wi", matrix, operand)

    base = normalize_quaternion(q[:, :4])
    if operation == "normalize":
        return q.at[:, :4].set(base)
    if operation == "difference":
        delta = quaternion_product(
            normalize_quaternion(operand[:, :4]), base.at[:, :3].multiply(-1)
        )
        delta = jnp.where(delta[:, 3:] < 0, -delta, delta)
        vec = delta[:, :3]
        norm2 = jnp.sum(vec * vec, axis=1, keepdims=True)
        norm = jnp.sqrt(jnp.where(norm2 > 1e-14, norm2, 1.0))
        factor = jnp.where(
            norm2 > 1e-14, 2 * jnp.arctan2(norm, delta[:, 3:]) / norm, 2.0 + norm2 / 3
        )
        factor = jnp.where(delta[:, 3:] <= 1.0e-7, jnp.nan, factor)
        return jnp.concatenate((vec * factor, operand[:, 4:] - q[:, 4:]), axis=1)
    if operation != "retract":
        raise ValueError(f"Unknown configuration operation {operation}")
    vec = 0.5 * scale * operand[:, :3]
    norm2 = jnp.sum(vec * vec, axis=1, keepdims=True)
    norm = jnp.sqrt(jnp.where(norm2 > 1e-14, norm2, 1.0))
    factor = jnp.where(norm2 > 1e-14, jnp.sinc(norm / jnp.pi), 1.0 - norm2 / 6)
    real = jnp.where(norm2 > 1e-14, jnp.cos(norm), 1.0 - norm2 / 2)
    rotation = quaternion_product(jnp.concatenate((vec * factor, real), axis=1), base)
    return jnp.concatenate(
        (normalize_quaternion(rotation), q[:, 4:] + scale * operand[:, 3:]), axis=1
    )


def configuration_rates(state: State) -> Array:
    """Read stored configuration rates.

    Args:
        state: Physical state for all worlds of one model.

    Returns:
        Derivatives of the stored coordinates with shape (W, nq).
    """
    if state.runtime.models[0].spec.root_joint.kind != "free":
        return state.v
    return apply_configuration_operation(state.q, state.v, "rate", has_free_root=True)
