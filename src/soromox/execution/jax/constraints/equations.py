"""Kinematic errors, tangent rows and convective acceleration."""

import jax
import jax.numpy as jnp
from jax import Array

from ....model import Closure, Frame, TransmissionCoordinateConstraint
from ...arrays import Parameters, State
from ...constraints import (
    ConstraintRows,
    EquationBlock,
)
from ..math.lie_algebra import so3

jax.tree_util.register_dataclass(
    ConstraintRows, data_fields=["values"], meta_fields=["owners", "operations"]
)


def _constraint_kinematics(
    params: Parameters, state: State, owners: tuple
) -> tuple[Array, Array]:
    """Read constraint residuals and tangent rows for position projection.

    Args:
        params: Physical fields.
        state: Trial state.
        owners: Ordered constraints.

    Returns:
        Residuals and tangent rows without velocity corrections.
    """
    return _constraint_motion(params, state, owners, compute_bias=False)[:2]


def _constraint_motion(
    params: Parameters, state: State, owners: tuple, *, compute_bias: bool
) -> tuple[Array, Array, Array]:
    """Assemble constraint position errors and their tangent Jacobians.

    Args:
        params: Physical fields.
        state: Trial state.
        owners: Ordered declarations.
        compute_bias: Include convective acceleration for dynamics.

    Returns:
        Position errors, tangent Jacobians and bias in world order.
    """
    runtime = state.runtime
    model = next(iter(runtime.groups))
    frames = {}
    gaps = []
    biases = []
    rows = []
    transmissions = None

    def frame_response(frame: Frame) -> tuple[Array, Array, Array]:
        """Reuse the primal transform produced by Jacobian evaluation.

        Args:
            frame: Constraint attachment.

        Returns:
            World poses, tangent columns and acceleration bias at this configuration.
        """
        if frame not in frames:
            zero = jnp.zeros((runtime.num_worlds, 6), state.v.dtype)
            if frame.owner is None:
                pose = jnp.asarray(frame.local_transform.matrix, dtype=state.q.dtype)
                frames[frame] = (
                    jnp.broadcast_to(pose, (runtime.num_worlds, 4, 4)),
                    jnp.zeros((runtime.num_worlds, 6, state.v.shape[1]), state.v.dtype),
                    zero,
                )
            else:
                result = runtime.query("jacobian").evaluate(
                    params,
                    state,
                    target=frame,
                    include_pose=True,
                    include_bias=compute_bias,
                )[0]
                frames[frame] = result if compute_bias else (*result, zero)
        return frames[frame]

    for entry in owners:
        if isinstance(entry, Closure):
            first, left, first_bias = frame_response(entry.first)
            second, right, second_bias = frame_response(entry.second)
            gaps.append(second[:, :3, 3] - first[:, :3, 3])
            rows.append(right[:, 3:] - left[:, 3:])
            biases.append(second_bias[:, 3:] - first_bias[:, 3:])
            if entry.kind == "weld":
                axes = first[:, :3, :3].swapaxes(1, 2)
                relative = axes @ second[:, :3, :3]
                omega = axes @ (right[:, :3] - left[:, :3])
                gaps.append(jax.vmap(so3.log)(relative))
                relative_rate = _product(right[:, :3] - left[:, :3], state.v)
                angular_bias = _product(
                    axes,
                    second_bias[:, :3]
                    - first_bias[:, :3]
                    - jnp.cross(_product(left[:, :3], state.v), relative_rate),
                )
                columns, rotation_bias = jax.vmap(
                    so3.rotation_vector_jacobian_and_bias
                )(gaps[-1], omega, state.v, angular_bias)
                rows.append(columns)
                biases.append(rotation_bias)
        else:
            sign = -1 if entry.relation == "upper" else 1
            if isinstance(entry, TransmissionCoordinateConstraint):
                if transmissions is None:
                    response = runtime.query("actuation_matrix").evaluate(
                        params,
                        state,
                        None,
                        None,
                        compute_efforts=False,
                        include_bias=compute_bias,
                    )[0]
                    if compute_bias:
                        response, transmission_bias = response
                    transmissions = response[model]
                index = model[entry.actuator].effort.start + entry.channel
                if compute_bias:
                    biases.append(sign * transmission_bias[:, index : index + 1])
                gaps.append(
                    sign
                    * (
                        transmissions.transmission_coordinates[:, index : index + 1]
                        - entry.target
                    )
                )
                rows.append(
                    sign
                    * transmissions.actuation_matrix[:, :, index, None].swapaxes(1, 2)
                )
            else:
                column = model[entry.coordinate]
                biases.append(jnp.zeros((runtime.num_worlds, 1), state.q.dtype))
                gaps.append(sign * (state.q[:, column.q] - entry.target))
                rows.append(
                    jnp.zeros_like(state.v).at[:, column.v].set(sign)[:, None, :]
                )
    if not gaps:
        return state.q[:, :0], state.v[:, None, :][:, :0], state.q[:, :0]
    return (
        jnp.concatenate(gaps, 1),
        jnp.concatenate(rows, 1),
        jnp.concatenate(biases, 1) if compute_bias else state.q[:, :0],
    )


@jax.default_matmul_precision("highest")
def evaluate_equations(
    params: Parameters, state: State, owners: tuple
) -> EquationBlock:
    """Assemble analytical position, velocity and acceleration equations.

    Args:
        params: Physical fields.
        state: Trial state.
        owners: Ordered declarations.

    Returns:
        Position, velocity, Jacobian and convective acceleration.
    """

    gap, jacobian, bias = _constraint_motion(params, state, owners, compute_bias=True)
    return EquationBlock(gap, _product(jacobian, state.v), jacobian, bias)


def product(jacobian: Array, vector: Array, transpose: bool) -> Array:
    """Apply a packed tangent map or its transpose.

    Args:
        jacobian: Constraint rows.
        vector: Generalized velocities or row multipliers.
        transpose: Map row multipliers to forces.

    Returns:
        One result per world.
    """
    matrix = jacobian.swapaxes(1, 2) if transpose else jacobian
    if (
        vector.ndim != 2
        or vector.shape[0] not in (1, matrix.shape[0])
        or vector.shape[1] != matrix.shape[2]
    ):
        raise ValueError("Incompatible constraint product")
    return _product(matrix, vector)


def _product(matrix: Array, vector: Array) -> Array:
    """Multiply each world matrix by its vector.

    Args:
        matrix: Matrix batch.
        vector: Column vectors in world order.

    Returns:
        Row values.
    """
    return jnp.einsum("wij,wj->wi", matrix, vector)
