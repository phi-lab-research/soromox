"""Instantaneous kinematics and mechanics for the first fixed base models."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .... import model as sm
from ... import mechanics as mech
from ...arrays import Parameters, State
from ...mechanics import layout
from ...queries import Query, UnsupportedQueryError
from ...runtime import ModelRuntime
from ...status import Status, StatusCode
from ..operands import map_worlds
from ..status import make_status
from .assembly import assemble
from .dynamics import eval_forward_dynamics, eval_inverse_dynamics
from .kinematics import frame_jacobian, frame_pose

jax.tree_util.register_dataclass(mech.DynamicsTerms)
_Result = Array | mech.DynamicsTerms[Array]


def _one(
    model: sm.Model,
    name: str,
    target: mech.Site | None,
    packed_params: Array,
    q: Array,
    v: Array,
    data: Array,
) -> tuple[_Result, Array]:
    """Evaluate a mechanical query in one world.

    Args:
        model: Built model shared across the batch.
        name: Validated mechanical query.
        target: Moving reference for frame queries, otherwise None.
        packed_params: Physical fields followed by body coordinates in model order.
        q: Generalized configuration of shape ``(nq,)``.
        v: Velocity of shape ``(nv,)``.
        data: Scalar or vector of frame coordinates, or load or acceleration of shape ``(nv,)``.

    Returns:
        Query value in runtime precision and a scalar integer status code.
        A failed result has NaNs in every component.
    """
    code = jnp.asarray(StatusCode.OK, dtype=jnp.int32)
    result: _Result
    if target is not None:
        valid = jnp.isfinite(q).all() & jnp.isfinite(data).all()
        if mech.components(model):
            valid &= (packed_params[layout.LENGTH] > 0) & jnp.all(
                (data >= 0)
                & (data <= (1.0 if target.fraction else packed_params[layout.LENGTH]))
            )

        def sample(coordinate: Array) -> Array:
            """Evaluate the requested frame at a material coordinate.

            Args:
                coordinate: Reference abscissa in meters or normalized fraction.

            Returns:
                A world transform of shape ``(4, 4)`` or Jacobian of shape ``(6, nv)``.
            """

            def pose(x: Array) -> tuple[Array, Array]:
                """Locate the target for differentiation.

                Args:
                    x: One configuration of shape ``(nq,)``.

                Returns:
                    World rotation matrix and origin in meters.
                """
                return frame_pose(
                    model,
                    packed_params,
                    x,
                    target,
                    coordinate,
                    jnp.zeros(3, dtype=q.dtype),
                )

            if name == "jacobian":
                return frame_jacobian(pose, q)
            rotation, position = pose(q)
            return (
                jnp.eye(4, dtype=q.dtype)
                .at[:3, :3]
                .set(rotation)
                .at[:3, 3]
                .set(position)
            )

        result = jax.vmap(sample)(data) if data.ndim else sample(data)
    else:
        terms, valid = assemble(model, name, packed_params, q, v)
        if name == "forward_dynamics":
            valid &= jnp.isfinite(data).all()
            result, singular = eval_forward_dynamics(terms, data)
            code = jnp.where(singular, int(StatusCode.SINGULAR), 0)
        elif name == "inverse_dynamics":
            result = eval_inverse_dynamics(terms, data)
        else:
            result = terms if name == "dynamics_terms" else getattr(terms, name)
    for leaf in jax.tree_util.tree_leaves(result):
        valid &= (code != 0) | jnp.isfinite(leaf).all()
    code = jnp.where(valid, code, int(StatusCode.INVALID_INPUT))
    return jax.tree_util.tree_map(
        lambda x: jnp.where(code == 0, x, jnp.nan), result
    ), code


def resolve(runtime: ModelRuntime, name: str) -> Query:
    """Build a mapped operation without compiling it.

    Args:
        runtime: Runtime prepared on a JAX device.
        name: Resolved query.

    Returns:
        Callable yielding a native value and status.
    """
    model = runtime.models[0]
    keys = mech.fields(model)

    def evaluate(
        params: Parameters,
        state: State,
        *,
        target: sm.Frame | None = None,
        generalized_input: Array | None = None,
        workspace: object | None = None,
        out: object | None = None,
        status: Status | None = None,
    ) -> tuple[_Result, Status]:
        """Validate operands and map the query across homogeneous worlds.

        Args:
            params: Physical leaves with one shared row or one row per world.
            state: Independent configurations and velocities on the runtime device.
            target: Frame selection for kinematics.
            generalized_input: Validated external force or prescribed acceleration.
            workspace: Must be None on JAX.
            out: Must be None on JAX.
            status: Must be None on JAX.

        Returns:
            A JAX array or DynamicsTerms with a leading world axis and diagnostics in world order.

        Raises:
            ValueError: If the device or world dimensions are incompatible.
            UnsupportedQueryError: If caller storage is requested on JAX.
        """
        if workspace is not None or out is not None or status is not None:
            raise UnsupportedQueryError(
                "JAX does not support workspace, out or status buffers"
            )
        values = [params._leaves[k] for k in keys]
        for _, attachment in mech.bodies(model):
            coords = runtime._ops.array(runtime, np.atleast_1d(attachment.coordinate))
            if coords.shape[0] not in (1, runtime.num_worlds):
                raise ValueError("Incorrect number of attachment rows")
            values.append(coords)
        mount = None
        if name in mech.KINEMATICS:
            assert target is not None
            mount = mech.site(model, target)
            data = runtime._ops.array(runtime, np.atleast_1d(mount.coordinate))
            if data.shape[0] not in (1, runtime.num_worlds):
                raise ValueError("Incorrect number of frame rows")
        else:
            data = (
                jnp.zeros(
                    (1, model.num_generalized_velocities),
                    dtype=runtime.dtype,
                    device=runtime.device,
                )
                if generalized_input is None
                else generalized_input
            )

        def one(
            q: Array, v: Array, operand: Array, *leaves: Array
        ) -> tuple[_Result, Array]:
            """Pack the physical fields selected by the world map.

            Args:
                q: One configuration vector.
                v: One generalized velocity vector.
                operand: Frame coordinates, applied load or acceleration for this world.
                *leaves: Physical fields and attachment coordinates in model order.

            Returns:
                One query value and scalar failure code.
            """
            packed_params = jnp.concatenate([jnp.ravel(x) for x in leaves])
            return _one(model, name, mount, packed_params, q, v, operand)

        result, code = map_worlds(
            one, runtime.num_worlds, state.q, state.v, data, *values
        )
        return result, make_status(code, mech.OPERATIONS.index(name) + 1)

    return mech.bind(runtime, name, evaluate)
