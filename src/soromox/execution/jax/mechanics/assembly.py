"""Project distributed and concentrated inertia and assemble generalized loads."""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from .... import model as sm
from ....utils.lie_algebra import so3
from ... import mechanics as mech
from .kinematics import PoseFunction, frame_jacobian, frame_pose


def _point(
    pose: PoseFunction, q: Array, v: Array, mass: Array, tensor: Array, g: Array
) -> tuple[Array, Array, Array]:
    """Project one central inertia onto the active coordinates.

    Args:
        pose: Map from configuration to the world pose of the center of mass.
        q: Configuration vector of length ``nq``.
        v: Generalized velocity of length ``nv = nq``.
        mass: Mass in kg, or linear density in kg/m for a rod sample.
        tensor: Local central inertia of shape ``(3, 3)`` in kg m², per
            meter for a rod sample.
        g: World gravity vector in m/s².

    Returns:
        Generalized inertia of shape ``(nv, nv)``, velocity bias and applied
        gravity of shape ``(nv,)``. Distributed terms are per reference meter.
    """
    rotation, _ = pose(q)
    jac, rate = jax.jvp(lambda x: frame_jacobian(pose, x), (q,), (v,))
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


def assemble(
    model: sm.Model, p: Array, q: Array, v: Array
) -> tuple[Array, Array, Array, Array, Array]:
    """Assemble mechanical terms for one world using the model quadrature.

    Args:
        model: Resolved rod or articulated model.
        p: Flattened physical fields followed by one coordinate per body.
        q: Configuration vector of length ``nq``.
        v: Velocity vector of length ``nv = nq``.

    Returns:
        Inertia matrix of shape ``(nv, nv)``, velocity bias, applied gravity,
        passive forces and a scalar validity flag. Each force has shape
        ``(nv,)`` and is conjugate to the corresponding generalized velocity.
    """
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
        R = so3.exp(jnp.array([angle, 0.0, 0.0], dtype=dtype))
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

        assert grid is not None

        def sample(u: Array) -> tuple[Array, Array, Array]:
            """Evaluate the distributed terms at one quadrature node.

            Args:
                u: Dimensionless fraction of the reference length.

            Returns:
                Inertia, bias and applied gravity per meter in generalized coordinates.
            """
            return _point(
                lambda x: frame_pose(model, p, x, mount, u, jnp.zeros(3, dtype)),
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
            partial(frame_pose, model, p, site=mount, coordinate=coord, com=center),
            q,
            v,
            mass,
            tensor,
            p[:3],
        )
        M, bias, gravity = M + matrix, bias + c, gravity + g
        start += 13
    return M, bias, gravity, passive, valid
