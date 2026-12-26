"""Instantaneous kinematics and mechanics for the first fixed base models."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .... import model as sm
from ... import mechanics as mech
from ...arrays import Control, Parameters, State
from ...runtime import ModelRuntime
from ...status import Status, StatusCode
from ..status import make_status
from .assembly import assemble
from .kinematics import frame_jacobian, frame_pose

jax.tree_util.register_dataclass(mech.DynamicsTerms)
_Result = Array | mech.DynamicsTerms[Array]


def _one(
    model: sm.Model,
    name: str,
    target: mech.Site | None,
    p: Array,
    q: Array,
    v: Array,
    data: Array,
) -> tuple[_Result, Array]:
    """Evaluate a mechanical query in one world.

    Args:
        model: Built model shared across the batch.
        name: Validated mechanical query.
        target: Moving reference for frame queries, otherwise None.
        p: Physical fields followed by body coordinates in model order.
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
            valid &= (p[3] > 0) & jnp.all(
                (data >= 0) & (data <= (1.0 if target.fraction else p[3]))
            )

        def sample(coord: Array) -> Array:
            """Evaluate the requested frame at a material coordinate.

            Args:
                coord: Reference abscissa in meters or normalized fraction.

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
                    model, p, x, target, coord, jnp.zeros(3, dtype=q.dtype)
                )

            if name == "jacobian":
                return frame_jacobian(pose, q)
            rot, pos = pose(q)
            return jnp.eye(4, dtype=q.dtype).at[:3, :3].set(rot).at[:3, 3].set(pos)

        result = jax.vmap(sample)(data) if data.ndim else sample(data)
    else:
        M, coriolis, gravity, passive, valid = assemble(model, name, p, q, v)
        if name == "forward_dynamics":
            valid &= jnp.isfinite(data).all()
            factor = jnp.linalg.cholesky(M)
            singular = ~jnp.isfinite(factor).all()
            code = jnp.where(singular, int(StatusCode.SINGULAR), 0)
            safe = jnp.where(singular, jnp.eye(q.size, dtype=q.dtype), factor)
            result = jax.scipy.linalg.cho_solve(
                (safe, True), data - coriolis - gravity - passive
            )
        elif name == "inverse_dynamics":
            result = M @ data + coriolis + gravity + passive
        else:
            terms = mech.DynamicsTerms(M, coriolis, gravity, passive)
            result = terms if name == "dynamics_terms" else getattr(terms, name)
    for leaf in jax.tree_util.tree_leaves(result):
        valid &= (code != 0) | jnp.isfinite(leaf).all()
    code = jnp.where(valid, code, int(StatusCode.INVALID_INPUT))
    return jax.tree_util.tree_map(
        lambda x: jnp.where(code == 0, x, jnp.nan), result
    ), code


def resolve(run: ModelRuntime, name: str) -> Callable[..., tuple[_Result, Status]]:
    """Build a mapped operation without compiling it.

    Args:
        run: Runtime prepared on a JAX device.
        name: Resolved query.

    Returns:
        Callable yielding a native value and status.
    """
    model = run.models[0]
    keys = mech.fields(model)

    def evaluate(
        params: Parameters,
        state: State,
        argument: Any = None,
        *,
        target: sm.Frame | None = None,
        control: Control | None = None,
        tau: jax.Array | None = None,
        acceleration: jax.Array | None = None,
    ) -> tuple[_Result, Status]:
        """Validate operands and map the query across homogeneous worlds.

        Args:
            params: Physical leaves with one shared row or one row per world.
            state: Independent configurations and velocities on the runtime device.
            argument: Positional frame, acceleration or control, according to the query.
            target: Frame with optional shared or per-world samples.
            control: Optional empty commands for unactuated dynamics.
            tau: Generalized loads of shape ``(1, nv)`` or ``(W, nv)``.
            acceleration: Desired accelerations with the same row convention.

        Returns:
            A JAX array or DynamicsTerms with a leading world axis and diagnostics in world order.

        Raises:
            TypeError: If an operand is incompatible or supplied twice.
            ValueError: If the device or world dimensions are incompatible.
            UnsupportedQueryError: If actuator projection is required.
        """
        target, vector = mech.inputs(
            run, name, params, state, argument, target, control, tau, acceleration
        )
        values = [params._leaves[k] for k in keys]
        for _, attachment in mech.bodies(model):
            coords = run._ops.array(run, np.atleast_1d(attachment.coordinate))
            if coords.shape[0] not in (1, run.num_worlds):
                raise ValueError("Incorrect number of attachment rows")
            values.append(coords)
        mount = None
        if name in mech.KINEMATICS:
            mount = mech.site(model, target)
            data = run._ops.array(run, np.atleast_1d(mount.coordinate))
            if data.shape[0] not in (1, run.num_worlds):
                raise ValueError("Incorrect number of frame rows")
        else:
            data = (
                jnp.zeros(
                    (1, model.num_generalized_velocities),
                    dtype=run.dtype,
                    device=run.device,
                )
                if vector is None
                else vector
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
            p = jnp.concatenate([jnp.ravel(x) for x in leaves])
            return _one(model, name, mount, p, q, v, operand)

        result, code = run._ops.map_worlds(
            one, run.num_worlds, state.q, state.v, data, *values
        )
        return result, make_status(code, mech.OPERATIONS.index(name) + 1)

    return evaluate
