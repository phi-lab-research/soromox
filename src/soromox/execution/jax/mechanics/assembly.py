"""Project distributed and attached inertias through a serial motion field."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import DynamicsTerms, layout
from .configuration import configuration_rate_matrix
from .kinematics import eval_frame_motion, point_jacobians
from .strain import basis


def _mass_properties(
    plan: layout.Dynamics, params: Array, q: Array
) -> tuple[Array, Array, Array, Array, Array]:
    """Integrate material properties and project elastic stresses.

    Args:
        plan: Mass sites in quadrature order followed by discrete bodies.
        params: One packed physical row.
        q: Configuration.

    Returns:
        Mass, local center, central inertia, elastic force and domain check.
    """
    rods = plan.sites[plan.sites[:, layout.SHAPE] != layout.BODY]
    bodies = plan.sites[
        plan.sites[:, layout.SHAPE] == layout.BODY, layout.FIELD
    ].astype(int)
    mass = params[bodies]
    com = params[bodies[:, None] + layout.COM + np.arange(3)]
    inertia = params[bodies[:, None] + layout.INERTIA_COM + np.arange(9)].reshape(
        len(bodies), 3, 3
    )
    valid = jnp.all(mass >= 0)
    if not len(rods):
        return mass, com, inertia, jnp.zeros_like(q), valid
    field = rods[:, layout.FIELD].astype(int)
    ds = params[rods[:, layout.LENGTH].astype(int)] * jnp.asarray(
        rods[:, layout.WEIGHT], dtype=q.dtype
    )
    kind = rods[:, layout.SHAPE]
    rect = kind == layout.RECTANGLE
    rho = params[field + layout.DENSITY]
    young = params[field + layout.YOUNG]
    nu = params[field + layout.POISSON]
    h = params[field + layout.HEIGHT]
    w = params[field + np.where(kind == layout.CIRCLE, layout.HEIGHT, layout.WIDTH)]
    angle = params[field + layout.ANGLE]
    valid &= jnp.all(
        (rho >= 0) & (h > 0) & (w > 0) & (young > 0) & (nu > -1) & (nu < 0.5) & (ds > 0)
    )
    area = h * w * jnp.where(rect, 1.0, jnp.pi)
    moment = area / jnp.where(rect, 12.0, 4.0)
    iy = moment * w * w
    iz = moment * h * h
    t = jnp.minimum(h, w) * 0.5
    perimeter = 2 * (h + w - 2 * t)
    torsion = jnp.where(
        rect,
        4 * ((h - t) * (w - t)) ** 2 * t / perimeter + perimeter * t**3 / 3,
        jnp.pi * (h * w) ** 3 / (h * h + w * w),
    )
    c, s = jnp.cos(angle), jnp.sin(angle)
    zero = jnp.zeros_like(c)
    unit = jnp.ones_like(c)
    rotation = jnp.stack([unit, zero, zero, zero, c, -s, zero, s, c], axis=1).reshape(
        -1, 3, 3
    )
    principal = jnp.stack([iy + iz, iy, iz], axis=1)
    tensor = (
        rotation * (principal * rho[:, None] * ds[:, None])[:, None, :]
    ) @ rotation.transpose(0, 2, 1)
    nodes = plan.path.targets[: len(rods)]
    steps = jnp.asarray(plan.path.steps[nodes], dtype=q.dtype)
    B = basis(plan.path, steps, jnp.asarray(rods[:, layout.FRACTION], dtype=q.dtype))
    strain = B @ q
    shear = young / (2 * (1 + nu))
    angular = jnp.stack([shear * torsion, young * iy, young * iz], axis=1)
    linear = area[:, None] * jnp.stack([young, shear * 5 / 6, shear * 5 / 6], axis=1)
    curvature = jnp.einsum("sji,sj->si", rotation, strain[:, :3])
    bending = jnp.einsum("sij,sj->si", rotation, angular * curvature)
    stress = jnp.concatenate([bending, linear * strain[:, 3:]], axis=1)
    elastic = jnp.einsum("sin,si,s->n", B, stress, ds)
    return (
        jnp.concatenate([area * rho * ds, mass]),
        jnp.concatenate([jnp.zeros((len(rods), 3), q.dtype), com]),
        jnp.concatenate([tensor, inertia]),
        elastic,
        valid,
    )


def assemble(
    plan: layout.Dynamics,
    name: str,
    params: Array,
    q: Array,
    v: Array,
    coordinates: Array,
) -> tuple[DynamicsTerms[Array], Array]:
    """Assemble compensation efforts and generalized inertia.

    Args:
        plan: Serial dynamics layout.
        name: Individual term or combined solve.
        params: One world of physical inputs.
        q: Generalized coordinates.
        v: Generalized velocities.
        coordinates: Material coordinates of the current world's attachments.

    Returns:
        Named mechanical terms and the domain check.
    """
    free = q.size != v.size
    physical = q
    q = q[1:] if free else q
    mass, com, inertia, passive, valid = _mass_properties(plan, params, q)
    valid &= jnp.isfinite(params).all() & jnp.isfinite(q).all() & jnp.isfinite(v).all()
    indices, axes, fields = plan.joints.T
    axis = params[axes[:, None] + np.arange(3)]
    valid &= jnp.all(jnp.abs(jnp.linalg.norm(axis, axis=1) - 1) < 1e-5)
    impedance = jnp.asarray(plan.impedance, dtype=q.dtype)
    passive = passive + impedance[:, 1:] @ jnp.concatenate((q, v)) - impedance[:, 0]
    passive = passive.at[indices].add(
        params[fields + layout.STIFFNESS] * (q[indices] - params[fields + layout.REST])
        + params[fields + layout.DAMPING] * v[indices]
    )
    matrix = jnp.diag(
        jnp.zeros_like(v).at[indices].set(params[fields + layout.ARMATURE])
    )
    coriolis = jnp.zeros_like(v)
    gravity = jnp.zeros_like(v)
    if name == "passive_force":
        return DynamicsTerms(matrix, coriolis, gravity, passive), valid

    def poses(configuration: Array) -> tuple[Array, tuple[Array, Array]]:
        """Shift body frames to their moving centers.

        Args:
            configuration: Differentiable configuration.

        Returns:
            Center transforms and auxiliary poses and validity.
        """
        frames, ok = eval_frame_motion(plan.path, params, configuration, coordinates)
        centers = frames.at[:, :3, 3].add(
            jnp.einsum("sij,sj->si", frames[:, :3, :3], com)
        )
        return centers, (centers, ok)

    def jacobians(configuration: Array) -> tuple[Array, tuple[Array, Array]]:
        """Evaluate all point motion maps together.

        Args:
            configuration: Configuration at the evaluation time.

        Returns:
            Velocity columns with primal poses and domain check.
        """
        derivative, (frames, ok) = jax.jacfwd(poses, has_aux=True)(configuration)
        columns = point_jacobians(frames, derivative)
        return (
            columns @ configuration_rate_matrix(configuration) if free else columns
        ), (
            frames,
            ok,
        )

    q = physical
    rate = None
    if name in (
        "dynamics_terms",
        "inverse_dynamics",
        "forward_dynamics",
        "coriolis_force",
    ):
        J, rate, (frames, ok) = jax.jvp(
            jacobians,
            (q,),
            (configuration_rate_matrix(q) @ v if free else v,),
            has_aux=True,
        )
    else:
        J, (frames, ok) = jacobians(q)
    valid &= ok
    angular, linear = J[:, :3], J[:, 3:]
    gravity = -jnp.einsum("s,sin,i->n", mass, linear, params[:3])
    if name != "gravity_force":
        rotation = frames[:, :3, :3]
        world = rotation @ inertia @ rotation.transpose(0, 2, 1)
        matrix += jnp.einsum("sin,sij,sjm->nm", angular, world, angular) + jnp.einsum(
            "s,sin,sim->nm", mass, linear, linear
        )
        if rate is not None:
            omega = angular @ v
            acceleration = rate @ v
            moment = jnp.einsum("sij,sj->si", world, acceleration[:, :3]) + jnp.cross(
                omega, jnp.einsum("sij,sj->si", world, omega)
            )
            coriolis = jnp.einsum("sin,si->n", angular, moment) + jnp.einsum(
                "s,sin,si->n", mass, linear, acceleration[:, 3:]
            )
    return DynamicsTerms(matrix, coriolis, gravity, passive), valid
