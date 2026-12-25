"""Instantaneous kinematics and mechanics for the first fixed base models."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .... import model as sm
from ... import mechanics as mech
from ...arrays import Control, Parameters, State
from ...runtime import ModelRuntime
from ...status import StatusCode
from ..status import make_status


def _skew(w):
    x, y, z = w
    return jnp.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=w.dtype)


def _exp(omega):
    """Return rotation and translation factor with smooth limits at zero."""
    t = omega @ omega
    small = t < 0.04
    angle = jnp.sqrt(jnp.where(small, 1.0, t))
    a = jnp.where(
        small,
        1 + t * (-1 / 6 + t * (1 / 120 + t * (-1 / 5040 + t / 362880))),
        jnp.sin(angle) / angle,
    )
    b = jnp.where(
        small,
        0.5 + t * (-1 / 24 + t * (1 / 720 + t * (-1 / 40320 + t / 3628800))),
        (1 - jnp.cos(angle)) / angle**2,
    )
    c = jnp.where(
        small,
        1 / 6 + t * (-1 / 120 + t * (1 / 5040 + t * (-1 / 362880 + t / 39916800))),
        (angle - jnp.sin(angle)) / angle**3,
    )
    w = _skew(omega)
    eye = jnp.eye(3, dtype=t.dtype)
    return eye + a * w + b * (w @ w), eye + b * w + c * (w @ w)


def _pose(model, p, q, site, coordinate, com):
    """Resolve orientation and position of a material point in world axes."""
    rot = jnp.eye(3, dtype=q.dtype)
    pos = jnp.zeros(3, dtype=q.dtype)
    active = mech.components(model)
    if active and site.depth:
        s = coordinate * p[3] if site.fraction else coordinate
        xi = p[10:16].at[jnp.array(active)].add(q) * s
        rot, left = _exp(xi[:3])
        pos = left @ xi[3:]
    elif site.depth:
        rot, _ = _exp(q[0] * p[3:6])
        if site.depth == 2:
            pos = rot @ jnp.array(model.spec.root.tip_transform.xyz, dtype=q.dtype)
            rot = rot @ _exp(q[1] * p[10:13])[0]
    local = site.transform
    pos = pos + rot @ jnp.asarray(local.xyz, dtype=q.dtype)
    rot = rot @ jnp.asarray(local.rotation, dtype=q.dtype)
    return rot, pos + rot @ com


def _jacobian(pose, q):
    """Express angular velocity and origin velocity in world axes."""
    rotation, _ = pose(q)
    dr, dx = jax.jacfwd(pose)(q)
    skew = jnp.einsum("ijk,lj->ilk", dr, rotation)
    return jnp.concatenate((skew[jnp.array([2, 0, 1]), jnp.array([1, 2, 0])], dx))


def _point(pose, q, v, mass, tensor, g):
    """Project a central inertia and its inertial and gravity loads."""
    rotation, _ = pose(q)
    jac, rate = jax.jvp(lambda x: _jacobian(pose, x), (q,), (v,))
    angular, linear = jac[:3], jac[3:]
    inertia = rotation @ tensor @ rotation.T
    matrix = angular.T @ inertia @ angular + mass * (linear.T @ linear)
    omega = angular @ v
    accel = rate @ v
    bias = (
        angular.T @ (inertia @ accel[:3] + jnp.cross(omega, inertia @ omega))
        + mass * linear.T @ accel[3:]
    )
    return matrix, bias, mass * linear.T @ g


def _terms(model, p, q, v):
    """Assemble inertia, velocity bias, gravity and applied passive forces."""
    dtype = q.dtype
    n = q.size
    M = jnp.zeros((n, n), dtype)
    bias = jnp.zeros_like(q)
    gravity = jnp.zeros_like(q)
    valid = jnp.isfinite(p).all() & jnp.isfinite(q).all() & jnp.isfinite(v).all()
    active = mech.components(model)
    if active:
        length, rho, h, w, E, nu, angle = p[3:10]
        valid &= (
            (length > 0)
            & (rho >= 0)
            & (w > 0)
            & (h > 0)
            & (E > 0)
            & (nu > -1)
            & (nu < 0.5)
        )
        area = h * w
        iy, iz = area * w * w / 12, area * h * h / 12
        t = jnp.minimum(h, w) / 2
        perimeter = 2 * (h + w - 2 * t)
        torsion = 4 * ((h - t) * (w - t)) ** 2 * t / perimeter + perimeter * t**3 / 3
        G = E / (2 * (1 + nu))
        R, _ = _exp(jnp.array([angle, 0.0, 0.0], dtype=dtype))
        angular = R @ jnp.diag(jnp.array([G * torsion, E * iy, E * iz])) @ R.T
        linear = jnp.diag(jnp.array([E, G * 5 / 6, G * 5 / 6])) * area
        full = jnp.zeros(6, dtype=dtype).at[jnp.array(active)].set(q)
        passive = (
            -length
            * jnp.concatenate((angular @ full[:3], linear @ full[3:]))[
                jnp.array(active)
            ]
        )
        tensor = rho * R @ jnp.diag(jnp.array([iy + iz, iy, iz])) @ R.T
        grid = model.link_layouts[0].quadrature
        mount = mech.site(model, model.spec.root.tip)

        def sample(u):
            return _point(
                lambda x: _pose(model, p, x, mount, u, jnp.zeros(3, dtype)),
                q,
                v,
                rho * area,
                tensor,
                p[:3],
            )

        samples = jax.vmap(sample)(jnp.array(grid.fractions, dtype=dtype))
        weights = length * jnp.array(grid.weights, dtype=dtype)
        M, bias, gravity = (jnp.tensordot(weights, x, axes=1) for x in samples)
        start = 16
    else:
        joints = p[3:17].reshape(2, 7)
        valid &= jnp.all(jnp.abs(jnp.linalg.norm(joints[:, :3], axis=1) - 1) < 1e-5)
        M = jnp.diag(joints[:, 6])
        K = jnp.array(mech.coupling(model), dtype=dtype)
        passive = (
            -joints[:, 4] * (q - joints[:, 3])
            - joints[:, 5] * v
            + K[:, 0]
            - K[:, 1:3] @ q
            - K[:, 3:] @ v
        )
        start = 17
    bodies = mech.bodies(model)
    for i, (_, mount) in enumerate(bodies):
        mass = p[start]
        center = p[start + 1 : start + 4]
        tensor = p[start + 4 : start + 13].reshape(3, 3)
        coord = p[i - len(bodies)]
        valid &= mass >= 0
        if active and not mount.fraction:
            valid &= coord <= p[3]
        matrix, c, g = _point(
            lambda x, m=mount, s=coord, r=center: _pose(model, p, x, m, s, r),
            q,
            v,
            mass,
            tensor,
            p[:3],
        )
        M, bias, gravity = M + matrix, bias + c, gravity + g
        start += 13
    return M, bias, gravity, passive, valid


def _one(model, name, target, p, q, v, data):
    """Compute a pure single-world value and integer failure code."""
    code = 0
    if target is not None:
        valid = jnp.isfinite(q).all() & jnp.isfinite(data).all()
        if mech.components(model):
            valid &= (p[3] > 0) & jnp.all(
                (data >= 0) & (data <= (1.0 if target.fraction else p[3]))
            )

        def sample(coord):
            def pose(x):
                return _pose(model, p, x, target, coord, jnp.zeros(3, dtype=q.dtype))

            if name == "jacobian":
                return _jacobian(pose, q)
            rot, pos = pose(q)
            return jnp.eye(4, dtype=q.dtype).at[:3, :3].set(rot).at[:3, 3].set(pos)

        result = jax.vmap(sample)(data) if data.ndim else sample(data)
    else:
        M, bias, gravity, passive, valid = _terms(model, p, q, v)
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
                "joint_impedance": passive,
            }[name]
    code = jnp.where(
        valid & ((code != 0) | jnp.isfinite(result).all()),
        code,
        int(StatusCode.INVALID_INPUT),
    )
    return jnp.where(code == 0, result, jnp.nan), code


def resolve(run: ModelRuntime, name: str) -> Any:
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
    ):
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

        def one(q, v, operand, *leaves):
            p = jnp.concatenate([jnp.ravel(x) for x in leaves])
            return _one(model, name, mount, p, q, v, operand)

        result, code = run._ops.map_worlds(
            one, run.num_worlds, state.q, state.v, data, *values
        )
        return result, make_status(code, mech.OPERATIONS.index(name) + 1)

    return evaluate
