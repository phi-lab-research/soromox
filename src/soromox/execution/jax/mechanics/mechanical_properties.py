"""Integrate inertial properties and local linear constitutive operators."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import layout, traversal
from ..math.lie_algebra import se3
from .strain_basis import eval_strain_basis


def _elastic_force(
    rows: np.ndarray, basis: Array, rotation: Array, moduli: Array, q: Array
) -> Array:
    """Project sectional stiffness in independent coordinate blocks.

    Args:
        rows: Traversal rows at material abscissas.
        basis: Strain columns at the material sites.
        rotation: Principal axes in the section frame.
        moduli: Principal stiffness components including quadrature weights.
        q: Internal coordinates in velocity order.

    Returns:
        Elastic compensation in generalized coordinates. Only the final
        block products depend on q, so scans can lift the projections.
    """
    bounds = rows[:, [traversal.START, traversal.STOP]].astype(int)
    # Split at changes of cell, including rigid spans with no strain coordinates.
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(bounds, axis=0), axis=1)) + 1]
    counts = np.diff(np.r_[starts, len(rows)])
    first, stop = bounds[starts].T
    force = jnp.zeros_like(q)
    for width, count in np.unique(np.column_stack((stop - first, counts)), axis=0):
        if not width:
            continue
        cells = np.flatnonzero((stop - first == width) & (counts == count))
        sites = starts[cells, None] + np.arange(count)
        columns = first[cells, None] + np.arange(width)
        local = basis[sites[:, :, None], :, columns[:, None, :]].transpose(0, 1, 3, 2)
        bending = jnp.swapaxes(rotation[sites], -1, -2) @ local[:, :, :3]
        modes = jnp.concatenate((bending, local[:, :, 3:]), axis=2)
        weighted = moduli[sites, ..., None] * modes
        stiffness = jnp.einsum("bsij,bsik->bjk", modes, weighted)
        effort = jnp.einsum("bij,bj->bi", stiffness, q[columns])
        force = force.at[columns].add(effort)
    return force


def _mass_properties(
    dynamics_layout: layout.DynamicsLayout, packed_params: Array, q: Array
) -> tuple[Array, Array, Array, Array, Array]:
    """Integrate material properties and project elastic stresses.

    Args:
        dynamics_layout: Mass sites in quadrature order followed by discrete bodies.
        packed_params: One packed physical row.
        q: Configuration.

    Returns:
        Mass, local center, central inertia, elastic force and domain check.
    """
    rods = dynamics_layout.mass_sites[
        dynamics_layout.mass_sites[:, layout.SHAPE] != layout.BODY
    ]
    bodies = dynamics_layout.mass_sites[
        dynamics_layout.mass_sites[:, layout.SHAPE] == layout.BODY, layout.FIELD
    ].astype(int)
    mass = packed_params[bodies]
    com = packed_params[bodies[:, None] + layout.COM + np.arange(3)]
    inertia = packed_params[
        bodies[:, None] + layout.INERTIA_COM + np.arange(9)
    ].reshape(len(bodies), 3, 3)
    valid = jnp.all(mass >= 0)
    if dynamics_layout.planar_link_offsets:
        offsets = np.asarray(dynamics_layout.planar_link_offsets, dtype=np.int32)[
            :, None
        ]
        valid &= jnp.all(packed_params[offsets + np.array([1, 2, 6])] == 0.0)
    if not len(rods):
        return mass, com, inertia, jnp.zeros_like(q), valid
    field = rods[:, layout.FIELD].astype(int)
    ds = packed_params[rods[:, layout.LENGTH].astype(int)] * jnp.asarray(
        rods[:, layout.WEIGHT], dtype=q.dtype
    )
    kind = rods[:, layout.SHAPE]
    rect = kind == layout.RECTANGLE
    rho = packed_params[field + layout.DENSITY]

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
        return packed_params[left] + weight * (
            packed_params[left + (rods[:, column] > 1)] - packed_params[left]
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
    nodes = dynamics_layout.motion_traversal.targets[: len(rods)]
    steps = jnp.asarray(dynamics_layout.motion_traversal.steps[nodes], dtype=q.dtype)
    B = eval_strain_basis(
        dynamics_layout.motion_traversal,
        steps,
        jnp.asarray(rods[:, layout.FRACTION], dtype=q.dtype),
        packed_params,
    )
    if dynamics_layout.site_layout.rigid_site_ranges:
        starts, stops = np.asarray(dynamics_layout.site_layout.rigid_site_ranges).T
        sites = np.concatenate(
            [np.arange(a, b) for a, b in dynamics_layout.site_layout.rigid_site_ranges]
        )
        groups = np.repeat(np.arange(len(starts)), stops - starts)
        B = B.at[sites].set(0.0)
    shear = young / (2 * (1 + nu))
    angular = jnp.stack([shear * torsion, young * iy, young * iz], axis=1)
    linear = area[:, None] * jnp.stack([young, shear * 5 / 6, shear * 5 / 6], axis=1)
    elastic_force = _elastic_force(
        dynamics_layout.motion_traversal.steps[nodes],
        B,
        rotation,
        jnp.concatenate((angular, linear), axis=1) * ds[:, None],
        q,
    )
    weights = area * rho * ds
    centers = jnp.zeros((len(rods), 3), q.dtype)
    if dynamics_layout.site_layout.rigid_site_ranges:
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
        reference = packed_params[offsets[:, None] + np.arange(1, 7)]
        frames = jax.vmap(se3.exp)(
            (fractions * packed_params[offsets])[:, None] * reference
        )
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
    active = (
        dynamics_layout.site_layout.active_site_indices
        if dynamics_layout.site_layout.rigid_site_ranges
        else slice(None)
    )
    return (
        jnp.concatenate([weights, mass])[active],
        jnp.concatenate([centers, com])[active],
        jnp.concatenate([tensor, inertia])[active],
        elastic_force,
        valid,
    )


def eval_armature_and_passive_terms(
    dynamics_layout: layout.DynamicsLayout,
    packed_params: Array,
    q: Array,
    v: Array,
    passive_force: Array,
) -> tuple[Array, Array, Array]:
    """Combine armature, coordinate impedance and distributed elastic loads.

    Args:
        dynamics_layout: Scalar joint offsets and coordinate impedance.
        packed_params: Packed physical inputs.
        q: Configuration aligned with the velocity indices.
        v: Generalized velocity.
        passive_force: Distributed elastic effort in velocity order.

    Returns:
        Diagonal armature, total passive effort and joint axis validity.
    """
    indices, axes, fields = dynamics_layout.scalar_joint_offsets.T
    axis = packed_params[axes[:, None] + np.arange(3)]
    valid = jnp.all(jnp.abs(jnp.linalg.norm(axis, axis=1) - 1) < 1e-5)
    impedance = dynamics_layout.coordinate_impedance
    if len(impedance.pairs):
        rows, columns = impedance.pairs.T
        stiffness, damping = jnp.asarray(impedance.coefficients, dtype=q.dtype).T
        loads = stiffness * q[columns] + damping * v[columns]
        passive_force = passive_force.at[rows].add(loads, indices_are_sorted=True)
        passive_force -= jnp.asarray(impedance.preload, dtype=q.dtype)
    passive_force = passive_force.at[indices].add(
        packed_params[fields + layout.STIFFNESS]
        * (q[indices] - packed_params[fields + layout.REST])
        + packed_params[fields + layout.DAMPING] * v[indices]
    )

    joint_armature = (
        jnp.zeros_like(v).at[indices].set(packed_params[fields + layout.ARMATURE])
    )
    return joint_armature, passive_force, valid


def mechanical_properties(
    dynamics_layout: layout.DynamicsLayout,
    packed_params: Array,
    q: Array,
    v: Array,
    dt: float,
    velocity_directions: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array | None]:
    """Assemble material terms and optional effective inertia columns.

    Args:
        dynamics_layout: Physical layout including mass sites and coordinate impedance.
        packed_params: Packed physical parameters for this world.
        q: Configuration aligned with velocity indices.
        v: Generalized velocities.
        dt: Implicit passive interval in seconds, or zero.
        velocity_directions: Local column selectors repeated over independent blocks.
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
        mass, com, inertia, passive_force, valid = _mass_properties(
            dynamics_layout, packed_params, position
        )
        joint_armature, passive_force, joints_valid = eval_armature_and_passive_terms(
            dynamics_layout, packed_params, position, velocity, passive_force
        )
        return passive_force, (mass, com, inertia, joint_armature, valid & joints_valid)

    effective_inertia_correction = None
    if dt:
        # Only internal coordinates enter the passive law, including at a free root.
        h = dt
        passive_force, passive_force_jvp, properties = jax.linearize(
            loads, q + h * v, v, has_aux=True
        )
        if velocity_directions is None:
            velocity_directions = jnp.eye(v.size, dtype=v.dtype)
        effective_inertia_correction = jax.vmap(
            passive_force_jvp, in_axes=1, out_axes=1
        )((h * h) * velocity_directions, h * velocity_directions)
    else:
        passive_force, properties = loads(q, v)
    mass, com, inertia, joint_armature, valid = properties
    return (
        mass,
        com,
        inertia,
        passive_force,
        joint_armature,
        valid,
        effective_inertia_correction,
    )
