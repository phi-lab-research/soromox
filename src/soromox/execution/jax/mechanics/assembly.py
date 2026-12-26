"""Project distributed and concentrated inertia and assemble generalized loads."""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from .... import model as sm
from ... import mechanics as mech
from ...mechanics import layout
from ..math.lie_algebra import so3
from ..math.spatial import angular_part, linear_part
from .kinematics import PoseFunction, frame_jacobian, frame_pose


def _point(
    name: str,
    pose: PoseFunction,
    q: Array,
    v: Array,
    mass: Array,
    inertia_com: Array,
    gravity: Array,
) -> tuple[Array, Array, Array]:
    """Project one central inertia onto the active coordinates.

    Args:
        name: Query selecting required projections.
        pose: Map from configuration to the world pose of the center of mass.
        q: Configuration vector of length ``nq``.
        v: Generalized velocity of length ``nv = nq``.
        mass: Mass in kg, or linear density in kg/m for a rod sample.
        inertia_com: Local central inertia of shape ``(3, 3)`` in kg m², per
            meter for a rod sample.
        gravity: World gravity vector in m/s².

    Returns:
        Generalized inertia of shape ``(nv, nv)``, Coriolis and centrifugal effort and
        gravity compensation of shape ``(nv,)``. Omitted terms are zero. Distributed terms are per meter.
    """
    combined = name not in mech.TERM_NAMES
    matrix = jnp.zeros((v.size, v.size), dtype=v.dtype)
    zero = jnp.zeros_like(v)
    if name == "gravity_force":
        linear = jax.jacfwd(lambda x: pose(x)[1])(q)
        return matrix, zero, -mass * linear.T @ gravity

    rotation, _ = pose(q)
    inertia = rotation @ inertia_com @ rotation.T
    if name == "inertia_matrix":
        jac = frame_jacobian(pose, q)
        rate = None
    else:
        jac, rate = jax.jvp(lambda x: frame_jacobian(pose, x), (q,), (v,))
    angular, linear = angular_part(jac), linear_part(jac)
    if combined or name == "inertia_matrix":
        matrix = angular.T @ inertia @ angular + mass * (linear.T @ linear)
    coriolis = zero
    if rate is not None:
        omega = angular @ v
        accel = rate @ v
        coriolis = angular.T @ (
            inertia @ angular_part(accel) + jnp.cross(omega, inertia @ omega)
        ) + mass * linear.T @ linear_part(accel)
    gravity_force = -mass * linear.T @ gravity if combined else zero
    return matrix, coriolis, gravity_force


def assemble(
    model: sm.Model, name: str, packed_params: Array, q: Array, v: Array
) -> tuple[mech.DynamicsTerms[Array], Array]:
    """Assemble mechanical terms for one world using the model quadrature.

    Args:
        model: Resolved rod or articulated model.
        name: Individual term name or a query needing all four terms.
        packed_params: Flattened physical fields followed by one coordinate per body.
        q: Configuration vector of length ``nq``.
        v: Velocity vector of length ``nv = nq``.

    Returns:
        Terms containing an inertia matrix of shape ``(nv, nv)``, Coriolis, gravity and
        passive compensation efforts and a scalar validity flag. Each force has shape
        ``(nv,)`` and is conjugate to the corresponding generalized velocity.
    """
    dtype = q.dtype
    num_dofs = q.size
    M = jnp.zeros((num_dofs, num_dofs), dtype)
    coriolis = jnp.zeros_like(q)
    gravity = jnp.zeros_like(q)
    valid = (
        jnp.isfinite(packed_params).all()
        & jnp.isfinite(q).all()
        & jnp.isfinite(v).all()
    )
    need_passive = name not in mech.TERM_NAMES or name == "passive_force"
    passive = jnp.zeros_like(q)
    strain_indices = mech.components(model)
    if strain_indices:
        length, rho, h, w, E, nu, angle = packed_params[
            layout.LENGTH : layout.REFERENCE_STRAIN
        ]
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
        R = so3.exp(jnp.array([angle, 0.0, 0.0], dtype=dtype))
        if need_passive:
            t = jnp.minimum(h, w) / 2
            perimeter = 2 * (h + w - 2 * t)
            torsion = (
                4 * ((h - t) * (w - t)) ** 2 * t / perimeter + perimeter * t**3 / 3
            )
            G = E / (2 * (1 + nu))
            angular = R @ jnp.diag(jnp.array([G * torsion, E * iy, E * iz])) @ R.T
            linear = jnp.diag(jnp.array([E, G * 5 / 6, G * 5 / 6])) * area
            full = jnp.zeros(6, dtype=dtype).at[jnp.array(strain_indices)].set(q)
            passive = (
                length
                * jnp.concatenate(
                    (angular @ angular_part(full), linear @ linear_part(full))
                )[jnp.array(strain_indices)]
            )
        if name != "passive_force":
            inertia_com = rho * R @ jnp.diag(jnp.array([iy + iz, iy, iz])) @ R.T
            grid = model.link_layouts[0].quadrature
            mount = mech.site(model, model.spec.root.tip)

            assert grid is not None

            def sample(fraction: Array) -> tuple[Array, Array, Array]:
                """Evaluate the distributed terms at one quadrature node.

                Args:
                    fraction: Dimensionless fraction of the reference length.

                Returns:
                    Inertia, coriolis and gravity compensation per meter in generalized coordinates.
                """
                return _point(
                    name,
                    lambda x: frame_pose(
                        model, packed_params, x, mount, fraction, jnp.zeros(3, dtype)
                    ),
                    q,
                    v,
                    rho * area,
                    inertia_com,
                    packed_params[: layout.GRAVITY_WIDTH],
                )

            samples = jax.vmap(sample)(jnp.array(grid.fractions, dtype=dtype))
            weights = length * jnp.array(grid.weights, dtype=dtype)
            M, coriolis, gravity = (jnp.tensordot(weights, x, axes=1) for x in samples)
            start = layout.ROD_END
    else:
        joints = packed_params[layout.FIRST_JOINT : layout.JOINTS_END].reshape(
            2, layout.JOINT_WIDTH
        )
        valid &= jnp.all(
            jnp.abs(jnp.linalg.norm(joints[:, layout.AXIS : layout.REST], axis=1) - 1)
            < 1e-5
        )
        M = jnp.diag(joints[:, layout.ARMATURE])
        if need_passive:
            K = jnp.array(mech.coupling(model), dtype=dtype)
            passive = (
                joints[:, layout.STIFFNESS] * (q - joints[:, layout.REST])
                + joints[:, layout.DAMPING] * v
                - K[:, 0]
                + K[:, 1:3] @ q
                + K[:, 3:] @ v
            )
        start = layout.JOINTS_END
    if name == "passive_force":
        return mech.DynamicsTerms(M, coriolis, gravity, passive), valid
    bodies = mech.bodies(model)
    for i, (_, mount) in enumerate(bodies):
        mass = packed_params[start + layout.MASS]
        center = packed_params[start + layout.COM : start + layout.INERTIA_COM]
        inertia_com = packed_params[
            start + layout.INERTIA_COM : start + layout.BODY_WIDTH
        ].reshape(3, 3)
        coordinate = packed_params[i - len(bodies)]
        valid &= mass >= 0
        if strain_indices and not mount.fraction:
            valid &= coordinate <= packed_params[layout.LENGTH]
        matrix, c, g = _point(
            name,
            partial(
                frame_pose,
                model,
                packed_params,
                site=mount,
                coordinate=coordinate,
                com=center,
            ),
            q,
            v,
            mass,
            inertia_com,
            packed_params[: layout.GRAVITY_WIDTH],
        )
        M, coriolis, gravity = M + matrix, coriolis + c, gravity + g
        start += layout.BODY_WIDTH
    return mech.DynamicsTerms(M, coriolis, gravity, passive), valid
