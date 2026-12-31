"""Kinematic errors, tangent rows and convective acceleration."""

import jax
import jax.numpy as jnp
from jax import Array

from ....model import Closure, Frame, TransmissionCoordinateConstraint
from ...arrays import Parameters, State
from ...constraints import (
    ConstraintRows,
    EquationBlock,
    replace_configuration_and_velocity,
)
from ..math.lie_algebra import so3

jax.tree_util.register_dataclass(
    ConstraintRows, data_fields=["values"], meta_fields=["owners", "operations"]
)


def _constraint_kinematics(
    params: Parameters, state: State, owners: tuple
) -> tuple[Array, Array]:
    """Assemble constraint position errors and their tangent Jacobians.

    Args:
        params: Physical fields.
        state: Trial state.
        owners: Ordered declarations.

    Returns:
        Position errors and tangent Jacobians in world order.
    """
    runtime = state.runtime
    model = next(iter(runtime.groups))
    frames = {}
    gaps = []
    rows = []
    transmissions = None

    def frame_response(frame: Frame) -> tuple[Array, Array]:
        """Reuse the primal transform produced by Jacobian evaluation.

        Args:
            frame: Constraint attachment.

        Returns:
            World poses and tangent columns at this configuration.
        """
        if frame not in frames:
            if frame.owner is None:
                pose = jnp.asarray(frame.local_transform.matrix, dtype=state.q.dtype)
                frames[frame] = (
                    jnp.broadcast_to(pose, (runtime.num_worlds, 4, 4)),
                    jnp.zeros((runtime.num_worlds, 6, state.v.shape[1]), state.v.dtype),
                )
            else:
                frames[frame] = runtime.query("jacobian").evaluate(
                    params, state, target=frame, include_pose=True
                )[0]
        return frames[frame]

    for entry in owners:
        if isinstance(entry, Closure):
            first, left = frame_response(entry.first)
            second, right = frame_response(entry.second)
            gaps.append(second[:, :3, 3] - first[:, :3, 3])
            rows.append(right[:, 3:] - left[:, 3:])
            if entry.kind == "weld":
                axes = first[:, :3, :3].swapaxes(1, 2)
                relative = axes @ second[:, :3, :3]
                omega = axes @ (right[:, :3] - left[:, :3])
                gaps.append(jax.vmap(so3.log)(relative))
                rows.append(
                    jax.vmap(jax.jacfwd(so3.log))(relative).reshape((-1, 3, 9))
                    @ jnp.cross(
                        omega.swapaxes(1, 2)[:, :, None, :],
                        relative.swapaxes(1, 2)[:, None, :, :],
                    )
                    .swapaxes(-1, -2)
                    .reshape((runtime.num_worlds, omega.shape[2], 9))
                    .swapaxes(1, 2)
                )
        else:
            sign = -1 if entry.relation == "upper" else 1
            if isinstance(entry, TransmissionCoordinateConstraint):
                if transmissions is None:
                    transmissions = runtime.query("actuation_matrix").evaluate(
                        params, state, None, None, compute_efforts=False
                    )[0][model]
                index = model[entry.actuator].effort.start + entry.channel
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
                gaps.append(sign * (state.q[:, column.q] - entry.target))
                rows.append(
                    jnp.zeros_like(state.v).at[:, column.v].set(sign)[:, None, :]
                )
    if not gaps:
        return state.q[:, :0], state.v[:, None, :][:, :0]
    return jnp.concatenate(gaps, 1), jnp.concatenate(rows, 1)


@jax.default_matmul_precision("highest")
def evaluate_equations(
    params: Parameters, state: State, owners: tuple
) -> EquationBlock:
    """Differentiate the velocity rows along the current tangent.

    Args:
        params: Physical fields.
        state: Trial state.
        owners: Ordered declarations.

    Returns:
        Position, velocity, Jacobian and convective acceleration.
    """

    def along(q: Array) -> tuple[Array, Array]:
        """Evaluate at a displaced configuration.

        Args:
            q: Configuration rows.

        Returns:
            Positions and tangent rows.
        """
        return _constraint_kinematics(
            params, replace_configuration_and_velocity(state, q, state.v), owners
        )

    (gap, jacobian), (_, rate) = jax.jvp(
        along, (state.q,), (state.runtime.configuration_derivative(state.q, state.v),)
    )
    return EquationBlock(
        gap, _product(jacobian, state.v), jacobian, _product(rate, state.v)
    )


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
