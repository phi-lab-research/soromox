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


def _one(
    model: sm.Model,
    name: str,
    target: mech.Site | None,
    p: Array,
    q: Array,
    v: Array,
    data: Array,
) -> tuple[Array, Array]:
    """Evaluate a mechanical query in one world.

    Args:
        model: Built model shared across the batch.
        name: Validated mechanical query.
        target: Moving reference for frame queries, otherwise None.
        p: Physical fields followed by body coordinates in model order.
        q: Generalized configuration of shape ``(nq,)``.
        v: Velocity of shape ``(nv,)``.
        data: Scalar or vector of frame coordinates, or applied load of shape ``(nv,)``.

    Returns:
        Query value in runtime precision and a scalar integer status code.
        A failed result has NaNs in every component.
    """
    code = jnp.asarray(StatusCode.OK, dtype=jnp.int32)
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
        M, bias, gravity, passive, valid = assemble(model, p, q, v)
        if name == "forward_dynamics":
            valid &= jnp.isfinite(data).all()
            factor = jnp.linalg.cholesky(M)
            singular = ~jnp.isfinite(factor).all()
            code = jnp.where(singular, int(StatusCode.SINGULAR), 0)
            safe = jnp.where(singular, jnp.eye(q.size, dtype=q.dtype), factor)
            result = jax.scipy.linalg.cho_solve(
                (safe, True), data + gravity + passive - bias
            )
        else:
            result = {
                "inertia": M,
                "bias": bias,
                "gravity": gravity,
                "passive_forces": passive,
            }[name]
    code = jnp.where(
        valid & ((code != 0) | jnp.isfinite(result).all()),
        code,
        int(StatusCode.INVALID_INPUT),
    )
    return jnp.where(code == 0, result, jnp.nan), code


def resolve(run: ModelRuntime, name: str) -> Callable[..., tuple[Array, Status]]:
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
    ) -> tuple[Array, Status]:
        """Validate operands and map the query across homogeneous worlds.

        Args:
            params: Physical leaves with one shared row or one row per world.
            state: Independent configurations and velocities on the runtime device.
            argument: Positional frame or control, according to the query.
            target: Frame with optional shared or per-world samples.
            control: Optional empty commands for unactuated dynamics.
            tau: Generalized loads of shape ``(1, nv)`` or ``(W, nv)``.

        Returns:
            A JAX array with leading world axis and diagnostics in world order.

        Raises:
            TypeError: If an operand is incompatible or supplied twice.
            ValueError: If the device or world dimensions are incompatible.
            UnsupportedQueryError: If actuator projection is required.
        """
        if argument is not None:
            if name in mech.KINEMATICS:
                if target is not None:
                    raise TypeError("Duplicate target")
                target = argument
            elif control is None:
                control = argument
            else:
                raise TypeError("Duplicate control")
        mech.inputs(run, name, params, state, control, tau)
        values = [params._leaves[k] for k in keys]
        for _, attachment in mech.bodies(model):
            coords = run._ops.array(run, np.atleast_1d(attachment.coordinate))
            if coords.shape[0] not in (1, run.num_worlds):
                raise ValueError("Incorrect number of attachment rows")
            values.append(coords)
        mount = None
        if name in mech.KINEMATICS:
            if target is None:
                raise TypeError("Supply a target Frame")
            mount = mech.site(model, target)
            data = run._ops.array(run, np.atleast_1d(mount.coordinate))
            if data.shape[0] not in (1, run.num_worlds):
                raise ValueError("Incorrect number of frame rows")
        else:
            if target is not None:
                raise TypeError("Unexpected target")
            data = (
                jnp.zeros(
                    (1, model.num_generalized_velocities),
                    dtype=run.dtype,
                    device=run.device,
                )
                if tau is None
                else tau
            )

        def one(
            q: Array, v: Array, operand: Array, *leaves: Array
        ) -> tuple[Array, Array]:
            """Pack the physical fields selected by the world map.

            Args:
                q: One configuration vector.
                v: One generalized velocity vector.
                operand: Frame coordinates or generalized loads for this world.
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
