"""Project distributed and attached inertias through a tree of motion increments."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import DynamicsTerms, layout, traversal
from ...mechanics.queries import ENERGY_COMPONENTS, TERM_NAMES
from ...queries import UnsupportedQueryError
from ..math.lie_algebra import se3
from .configuration import configuration_rate_matrix
from .kinematics import eval_frame_motion, point_jacobians
from .strain_basis import eval_strain_basis


def mass_path(dynamics: layout.Dynamics) -> traversal.Traversal:
    """Retain one world transform per composite rigid inertia.

    Args:
        dynamics: Original quadrature layout.

    Returns:
        Traversal with the fixed shape samples represented by their common base.
    """
    if not dynamics.rigid_groups:
        return dynamics.path
    return replace(
        dynamics.path, targets=dynamics.path.targets[_active_site_indices(dynamics)]
    )


def _active_site_indices(dynamics: layout.Dynamics) -> np.ndarray:
    """Select the first record of each rigid aggregate.

    Args:
        dynamics: Original quadrature layout.

    Returns:
        Indices of the retained sample records.
    """
    active = np.ones(len(dynamics.sites), bool)
    for first, stop in dynamics.rigid_groups:
        active[first + 1 : stop] = False
    return np.flatnonzero(active)


def _mass_properties(
    dynamics: layout.Dynamics, params: Array, q: Array
) -> tuple[Array, Array, Array, Array, Array]:
    """Integrate material properties and project elastic stresses.

    Args:
        dynamics: Mass sites in quadrature order followed by discrete bodies.
        params: One packed physical row.
        q: Configuration.

    Returns:
        Mass, local center, central inertia, elastic force and domain check.
    """
    rods = dynamics.sites[dynamics.sites[:, layout.SHAPE] != layout.BODY]
    bodies = dynamics.sites[
        dynamics.sites[:, layout.SHAPE] == layout.BODY, layout.FIELD
    ].astype(int)
    mass = params[bodies]
    com = params[bodies[:, None] + layout.COM + np.arange(3)]
    inertia = params[bodies[:, None] + layout.INERTIA_COM + np.arange(9)].reshape(
        len(bodies), 3, 3
    )
    valid = jnp.all(mass >= 0)
    if dynamics.planar_link_offsets:
        offsets = np.asarray(dynamics.planar_link_offsets, dtype=np.int32)[:, None]
        valid &= jnp.all(params[offsets + np.array([1, 2, 6])] == 0.0)
    if not len(rods):
        return mass, com, inertia, jnp.zeros_like(q), valid
    field = rods[:, layout.FIELD].astype(int)
    ds = params[rods[:, layout.LENGTH].astype(int)] * jnp.asarray(
        rods[:, layout.WEIGHT], dtype=q.dtype
    )
    kind = rods[:, layout.SHAPE]
    rect = kind == layout.RECTANGLE
    rho = params[field + layout.DENSITY]

    def sample(start: np.ndarray, column: int) -> Array:
        """Interpolate a packed operand at all quadrature sites.

        Args:
            start: First knot indices.
            column: Profile metadata offset.

        Returns:
            One physical value per sample.
        """
        left = start + rods[:, column + 1].astype(int)
        weight = jnp.asarray(rods[:, column + 2], dtype=q.dtype)
        return params[left] + weight * (
            params[left + (rods[:, column] > 1)] - params[left]
        )

    m = rods[:, layout.MATERIAL_COUNT].astype(int)
    n = rods[:, layout.SECTION_COUNT].astype(int)
    base = field + 1 + 2 * m
    young = sample(field + 1, layout.MATERIAL_COUNT)
    nu = sample(field + 1 + m, layout.MATERIAL_COUNT)
    angle = sample(base, layout.SECTION_COUNT)
    h = sample(base + n, layout.SECTION_COUNT)
    w = sample(base + np.where(kind == layout.CIRCLE, n, 2 * n), layout.SECTION_COUNT)
    hi, wi = jnp.asarray(rods[:, layout.INNER_Y : layout.INNER_Z + 1].T, dtype=q.dtype)
    valid &= jnp.all((hi < h) & (wi < w))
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
    inner = hi * wi * jnp.where(rect, 1.0, jnp.pi)
    inner_moment = inner / jnp.where(rect, 12.0, 4.0)
    area -= inner
    iy -= inner_moment * wi**2
    iz -= inner_moment * hi**2
    ti = jnp.minimum(hi, wi) * 0.5
    pi = jnp.where(hi > 0, 2 * (hi + wi - 2 * ti), 1.0)
    torsion -= jnp.where(
        rect,
        4 * ((hi - ti) * (wi - ti)) ** 2 * ti / pi + pi * ti**3 / 3,
        inner * hi**2 * wi**2 / jnp.where(hi > 0, hi**2 + wi**2, 1.0),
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
    nodes = dynamics.path.targets[: len(rods)]
    steps = jnp.asarray(dynamics.path.steps[nodes], dtype=q.dtype)
    B = eval_strain_basis(
        dynamics.path,
        steps,
        jnp.asarray(rods[:, layout.FRACTION], dtype=q.dtype),
        params,
    )
    if dynamics.rigid_groups:
        starts, stops = np.asarray(dynamics.rigid_groups).T
        sites = np.concatenate([np.arange(a, b) for a, b in dynamics.rigid_groups])
        groups = np.repeat(np.arange(len(starts)), stops - starts)
        B = B.at[sites].set(0.0)
    strain = B @ q
    shear = young / (2 * (1 + nu))
    angular = jnp.stack([shear * torsion, young * iy, young * iz], axis=1)
    linear = area[:, None] * jnp.stack([young, shear * 5 / 6, shear * 5 / 6], axis=1)
    curvature = jnp.einsum("sji,sj->si", rotation, strain[:, :3])
    bending = jnp.einsum("sij,sj->si", rotation, angular * curvature)
    stress = jnp.concatenate([bending, linear * strain[:, 3:]], axis=1)
    elastic = jnp.einsum("sin,si,s->n", B, stress, ds)
    weights = area * rho * ds
    centers = jnp.zeros((len(rods), 3), q.dtype)
    if dynamics.rigid_groups:
        # Trace one transform and reduction for all rigid quadrature points.
        def aggregate(values: Array) -> Array:
            """Sum quadrature contributions for each rigid link.

            Args:
                values: One scalar, vector or tensor per rigid sample.

            Returns:
                Totals ordered by the link's first site.
            """
            return jax.ops.segment_sum(
                values, groups, num_segments=len(starts), indices_are_sorted=True
            )

        offsets = rods[sites, layout.LENGTH].astype(int)
        fractions = jnp.asarray(rods[sites, layout.FRACTION], dtype=q.dtype)
        reference = params[offsets[:, None] + np.arange(1, 7)]
        frames = jax.vmap(se3.exp)((fractions * params[offsets])[:, None] * reference)
        rotation = frames[:, :3, :3]
        position = frames[:, :3, 3]
        part = weights[sites]
        total = aggregate(part)
        center = (
            aggregate(part[:, None] * position)
            / jnp.where(total > 0, total, 1.0)[:, None]
        )
        delta = position - center[groups]
        second = aggregate(part[:, None, None] * delta[:, :, None] * delta[:, None, :])
        combined = aggregate(rotation @ tensor[sites] @ rotation.transpose(0, 2, 1))
        combined += (
            jnp.eye(3, dtype=q.dtype)
            * jnp.trace(second, axis1=-2, axis2=-1)[:, None, None]
            - second
        )
        # Only the first site of each group survives the active selection.
        tensor = tensor.at[starts].set(combined)
        centers = centers.at[starts].set(center)
        weights = weights.at[starts].set(total)
    active = _active_site_indices(dynamics) if dynamics.rigid_groups else slice(None)
    return (
        jnp.concatenate([weights, mass])[active],
        jnp.concatenate([centers, com])[active],
        jnp.concatenate([tensor, inertia])[active],
        elastic,
        valid,
    )


def eval_joint_terms(
    dynamics: layout.Dynamics, params: Array, q: Array, v: Array, passive: Array
) -> tuple[Array, Array, Array]:
    """Combine joint and distributed terms for either dynamics algorithm.

    Args:
        dynamics: Joint offsets and impedance layout.
        params: Packed physical inputs.
        q: Configuration aligned with the velocity indices.
        v: Generalized velocity.
        passive: Distributed elastic effort in velocity order.

    Returns:
        Diagonal armature, total passive effort and joint axis validity.
    """
    indices, axes, fields = dynamics.joints.T
    axis = params[axes[:, None] + np.arange(3)]
    valid = jnp.all(jnp.abs(jnp.linalg.norm(axis, axis=1) - 1) < 1e-5)
    impedance = jnp.asarray(dynamics.impedance, dtype=q.dtype)
    passive = passive + impedance[:, 1:] @ jnp.concatenate((q, v)) - impedance[:, 0]
    passive = passive.at[indices].add(
        params[fields + layout.STIFFNESS] * (q[indices] - params[fields + layout.REST])
        + params[fields + layout.DAMPING] * v[indices]
    )

    armature = jnp.zeros_like(v).at[indices].set(params[fields + layout.ARMATURE])
    return armature, passive, valid


def mechanical_properties(
    dynamics: layout.Dynamics,
    params: Array,
    q: Array,
    v: Array,
    dt: float,
    seeds: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array | None]:
    """Assemble material terms and optional effective inertia columns.

    Args:
        dynamics: Physical layout including mass sites and joint impedances.
        params: Packed physical parameters for this world.
        q: Configuration aligned with velocity indices.
        v: Generalized velocities.
        dt: Implicit passive interval in seconds, or zero.
        seeds: Local column selectors repeated over independent blocks.
            Use the full identity for a dense solve.

    Returns:
        Site masses, centers and inertias, passive effort, joint armature,
        validity and optional columns of h² K + h D in velocity order.
    """

    def loads(position: Array, velocity: Array) -> tuple[Array, tuple[Array, ...]]:
        """Evaluate passive loads with mass properties as auxiliary outputs.

        Args:
            position: Internal configuration in velocity order.
            velocity: Generalized velocity.

        Returns:
            Passive loads and the mechanical data independent of the perturbation.
        """
        mass, com, inertia, passive, valid = _mass_properties(
            dynamics, params, position
        )
        armature, passive, joints_valid = eval_joint_terms(
            dynamics, params, position, velocity, passive
        )
        return passive, (mass, com, inertia, armature, valid & joints_valid)

    correction = None
    if dt:
        # Only internal coordinates enter the passive law, including at a free root.
        h = dt
        passive, response, properties = jax.linearize(loads, q + h * v, v, has_aux=True)
        if seeds is None:
            seeds = jnp.eye(v.size, dtype=v.dtype)
        correction = jax.vmap(response, in_axes=1, out_axes=1)(
            (h * h) * seeds, h * seeds
        )
    else:
        passive, properties = loads(q, v)
    mass, com, inertia, armature, valid = properties
    return mass, com, inertia, passive, armature, valid, correction


# Reduced precision projections can erase small positive inertia pivots
# before the dense solve, especially on compliant branches with heavy tips.
@jax.default_matmul_precision("highest")
def assemble(
    dynamics: layout.Dynamics,
    name: str,
    params: Array,
    q: Array,
    v: Array,
    coordinates: Array,
    *,
    dt: float = 0.0,
) -> tuple[DynamicsTerms[Array] | Array, Array]:
    """Assemble compensation efforts, generalized inertia or a scalar energy.

    Args:
        dynamics: Tree dynamics layout.
        name: Individual term or combined solve.
        params: One world of physical inputs.
        q: Generalized coordinates.
        v: Generalized velocities.
        coordinates: Material coordinates of the current world's attachments.
        dt: Implicit passive interval in seconds, or zero.

    Returns:
        Named mechanical terms or a scalar energy and the domain check.

    Raises:
        UnsupportedQueryError: If no dynamics assembly is defined for the query.
    """
    components = ENERGY_COMPONENTS.get(name)
    coupled = name in ("dynamics_terms", "forward_dynamics")
    if (
        components is None
        and not coupled
        and name not in TERM_NAMES
        and name != "static_residual"
    ):
        raise UnsupportedQueryError(f"Unknown dynamics assembly: {name}")
    free = q.size != v.size
    physical = q
    q = q[1:] if free else q
    mass, com, inertia, passive, armature, valid, correction = mechanical_properties(
        dynamics, params, q, v, dt
    )
    valid &= (
        jnp.isfinite(params).all()
        & jnp.isfinite(physical).all()
        & jnp.isfinite(v).all()
    )

    def poses(configuration: Array) -> tuple[Array, tuple[Array, Array]]:
        """Shift body frames to their moving centers.

        Args:
            configuration: Differentiable configuration.

        Returns:
            Center transforms and auxiliary poses and validity.
        """
        frames, ok = eval_frame_motion(
            mass_path(dynamics), params, configuration, coordinates
        )
        centers = frames.at[:, :3, 3].add(
            jnp.einsum("sij,sj->si", frames[:, :3, :3], com)
        )
        return centers, (centers, ok)

    if components is not None:
        energy = jnp.zeros((), dtype=v.dtype)
        if "elastic" in components:
            indices, _, fields = dynamics.joints.T
            impedance = jnp.asarray(dynamics.impedance, dtype=q.dtype)
            preload = (
                impedance[:, 0]
                .at[indices]
                .add(params[fields + layout.STIFFNESS] * params[fields + layout.REST])
            )
            rest = dynamics.rest_energy + 0.5 * jnp.sum(
                params[fields + layout.STIFFNESS] * params[fields + layout.REST] ** 2
            )
            damping = impedance[:, 1 + v.size :] @ v
            damping = damping.at[indices].add(
                params[fields + layout.DAMPING] * v[indices]
            )
            energy += 0.5 * q @ (passive - damping - preload) + rest
        if "kinetic" in components:
            # A single directional derivative gives all center velocities.
            velocity = configuration_rate_matrix(physical) @ v if free else v
            frames, rates, (_, ok) = jax.jvp(
                poses, (physical,), (velocity,), has_aux=True
            )
            valid &= ok
            spin = frames[:, :3, :3].transpose(0, 2, 1) @ rates[:, :3, :3]
            omega = spin[:, [2, 0, 1], [1, 2, 0]]
            linear = rates[:, :3, 3]
            energy += 0.5 * (
                jnp.einsum("si,sij,sj->", omega, inertia, omega)
                + jnp.einsum("s,si,si->", mass, linear, linear)
                + armature @ (v**2)
            )
        if "gravitational" in components:
            if "kinetic" not in components:
                frames, (_, ok) = poses(physical)
                valid &= ok
            energy -= mass @ (frames[:, :3, 3] @ params[:3])
        return energy, valid

    matrix = jnp.diag(armature)
    if correction is not None:
        matrix += correction
    coriolis = jnp.zeros_like(v)
    gravity = jnp.zeros_like(v)
    if name == "passive_force":
        return DynamicsTerms(matrix, coriolis, gravity, passive), valid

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
    if coupled or name == "coriolis_force":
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
    if name == "static_residual":
        return DynamicsTerms(matrix, coriolis, gravity, passive), valid
    if dynamics.supports_planar_inertia:
        spin = angular[:, 2]
        iz = inertia[:, 2, 2]
        matrix += jnp.einsum("sn,sm,s->nm", spin, spin, iz) + jnp.einsum(
            "sin,sim,s->nm", linear[:, :2], linear[:, :2], mass
        )
        if rate is not None:
            acceleration = rate @ v
            coriolis = spin.T @ (iz * acceleration[:, 2]) + jnp.einsum(
                "sin,si,s->n", linear[:, :2], acceleration[:, 3:5], mass
            )
    elif name != "gravity_force":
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
