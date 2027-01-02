"""Integrate inertial properties and local linear constitutive operators."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import layout, traversal
from ...mechanics.constitutive_laws import ellipse_shear_factor, rectangular_shear_area
from ..math.lie_algebra import se3
from .strain_basis import eval_strain_basis


def _project(operator: Array, inputs: Array, modes: Array) -> Array:
    """Apply a projected matrix to a block of displacements or rates.

    Args:
        operator: Diagonal or full weighted sectional matrices.
        inputs: Generalized coordinates or velocities.
        modes: Corresponding basis columns.

    Returns:
        Local restoring or viscous effort columns.
    """
    weighted = operator[..., None] * modes if operator.ndim == 3 else operator @ modes
    projected = jnp.einsum("bsij,bsik->bjk", modes, weighted)
    return jnp.einsum("bij,bj...->bi...", projected, inputs)


def _sectional_force(
    rows: np.ndarray,
    basis: Array,
    rotation: Array,
    stiffness: Array,
    damping: Array,
    q: Array,
    v: Array,
) -> Array:
    """Project sectional stiffness and damping in independent coordinate blocks.

    Args:
        rows: Traversal rows at material abscissas.
        basis: Strain columns at the material sites.
        rotation: Principal axes in the section frame.
        stiffness: Principal diagonal or full material stiffness with quadrature weights.
        damping: Corresponding viscous coefficients.
        q: Internal coordinates or displacement columns in velocity order.
        v: Velocity or rate columns in velocity order.

    Returns:
        Passive compensation in generalized coordinates. The projections
        depend only on physical inputs, so scans can lift them.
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
        modes = local
        if stiffness.ndim == 2:
            axes = jnp.swapaxes(rotation[sites], -1, -2)
            modes = jnp.concatenate(
                (axes @ local[:, :, :3], axes @ local[:, :, 3:]), axis=2
            )

        effort = _project(stiffness[sites], q[columns], modes) + _project(
            damping[sites], v[columns], modes
        )
        force = force.at[columns].add(effort)
    return force


def _mass_properties(
    dynamics_layout: layout.DynamicsLayout, packed_params: Array, q: Array, v: Array
) -> tuple[Array, Array, Array, Array, Array]:
    """Integrate material properties and project passive stresses.

    Args:
        dynamics_layout: Mass sites in quadrature order followed by discrete bodies.
        packed_params: One packed physical row.
        q: Configuration or displacement columns in velocity order.
        v: Corresponding velocity columns.

    Returns:
        Mass, local center, central inertia, passive force and domain check.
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
    prescribed = rods[:, layout.PRESCRIBED] != 0
    base = field + 1 + np.where(prescribed, 72, 3) * m
    young = jnp.where(prescribed, 1.0, sample(field + 1, layout.MATERIAL_COUNT))
    second = jnp.where(prescribed, 0.0, sample(field + 1 + m, layout.MATERIAL_COUNT))
    viscosity = jnp.where(
        prescribed, 0.0, sample(field + 1 + 2 * m, layout.MATERIAL_COUNT)
    )
    valid &= jnp.all(viscosity >= 0)
    supplied_shear = rods[:, layout.SHEAR_MODULUS_INPUT] != 0
    nu = jnp.where(
        supplied_shear, young / (2 * jnp.where(supplied_shear, second, 1.0)) - 1, second
    )
    shear = jnp.where(supplied_shear, second, young / (2 * (1 + nu)))
    angle = sample(base, layout.SECTION_COUNT)
    h = sample(base + n, layout.SECTION_COUNT)
    w = sample(base + np.where(kind == layout.CIRCLE, n, 2 * n), layout.SECTION_COUNT)
    hi, wi = jnp.asarray(rods[:, layout.INNER_Y : layout.INNER_Z + 1].T, dtype=q.dtype)
    valid &= jnp.all((hi < h) & (wi < w))
    valid &= jnp.all(
        (rho >= 0)
        & (h > 0)
        & (w > 0)
        & (young > 0)
        & (nu > -1)
        & (nu <= 0.5)
        & (shear > 0)
        & (ds > 0)
    )
    area = h * w * jnp.where(rect, 1.0, jnp.pi)
    moment = area / jnp.where(rect, 12.0, 4.0)
    iy = moment * w * w
    iz = moment * h * h
    inner = hi * wi * jnp.where(rect, 1.0, jnp.pi)
    inner_moment = inner / jnp.where(rect, 12.0, 4.0)
    area -= inner
    iy -= inner_moment * wi**2
    iz -= inner_moment * hi**2
    metadata = jnp.asarray(rods, dtype=q.dtype)
    override = metadata[:, layout.TORSION]
    thickness = jnp.where(hi > 0, h - hi, jnp.minimum(h, w)) * 0.5
    perimeter = 2 * (h + w - 2 * thickness)
    valid &= jnp.all(
        prescribed
        | ~rect
        | (hi == 0)
        | (override != 0)
        | jnp.isclose(h - hi, w - wi, rtol=1e-6, atol=1e-7 * jnp.maximum(h, w))
    )
    torsion = jnp.where(
        rect,
        4 * ((h - thickness) * (w - thickness)) ** 2 * thickness / perimeter
        + perimeter * thickness**3 / 3,
        4 * iy * iz / (iy + iz),
    )
    torsion = jnp.where(
        override > 0, override, jnp.where(override < 0, iy + iz, torsion)
    )
    ratio = (hi / h) ** 2
    term = (1 + ratio) ** 2
    circular = 6 * (1 + nu) * term / ((7 + 6 * nu) * term + (20 + 12 * nu) * ratio)
    sy, sz = area * circular, area * circular
    if np.any(rect):
        sy = jnp.where(rect, rectangular_shear_area(h, w, hi, wi), sy)
        sz = jnp.where(rect, rectangular_shear_area(w, h, wi, hi), sz)
    if np.any(kind == layout.ELLIPSE):
        ellipse = kind == layout.ELLIPSE
        sy = jnp.where(ellipse, area * ellipse_shear_factor(h, w, nu), sy)
        sz = jnp.where(ellipse, area * ellipse_shear_factor(w, h, nu), sz)
    if np.any(rods[:, layout.TABLE_Y]):
        table = metadata[:, layout.TABLE_Y] > 0
        valid &= jnp.all(
            ~table
            | (
                jnp.isclose(h, metadata[:, layout.TABLE_Y], rtol=2e-7, atol=0)
                & jnp.isclose(w, metadata[:, layout.TABLE_Z], rtol=2e-7, atol=0)
            )
        )
        sy = jnp.where(
            table,
            area
            * (1 + nu)
            / jnp.where(
                table,
                metadata[:, layout.COMPLIANCE_Y] + nu * metadata[:, layout.SLOPE_Y],
                1.0,
            ),
            sy,
        )
        sz = jnp.where(
            table,
            area
            * (1 + nu)
            / jnp.where(
                table,
                metadata[:, layout.COMPLIANCE_Z] + nu * metadata[:, layout.SLOPE_Z],
                1.0,
            ),
            sz,
        )
    sy = jnp.where(
        metadata[:, layout.SHEAR_Y] > 0, area * metadata[:, layout.SHEAR_Y], sy
    )
    sz = jnp.where(
        metadata[:, layout.SHEAR_Z] > 0, area * metadata[:, layout.SHEAR_Z], sz
    )
    valid &= jnp.all(prescribed | ((sy > 0) & (sz > 0) & (torsion > 0)))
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
    angular = jnp.stack([shear * torsion, young * iy, young * iz], axis=1)
    linear = jnp.stack([young * area, shear * sy, shear * sz], axis=1)
    stiffness = jnp.concatenate((angular, linear), axis=1) * ds[:, None]
    damping = (
        jnp.stack([torsion, 3 * iy, 3 * iz, 3 * area, sy, sz], axis=1)
        * (viscosity * ds)[:, None]
    )
    if np.any(prescribed):
        # Rotate only isotropic diagonal operators. Prescribed matrices
        # already use the link's material frame, including cross terms.
        axes = jnp.zeros((len(rods), 6, 6), dtype=q.dtype)
        axes = axes.at[:, :3, :3].set(rotation).at[:, 3:, 3:].set(rotation)
        selected = np.flatnonzero(prescribed)
        left = rods[selected, layout.MATERIAL_LEFT].astype(int)
        weight = jnp.asarray(rods[selected, layout.MATERIAL_WEIGHT], dtype=q.dtype)

        def operator(diagonal: Array, offset: int) -> tuple[Array, Array]:
            """Interpolate and insert coupled operators into a mixed batch.

            Args:
                diagonal: Integrated isotropic diagonal entries.
                offset: Zero for stiffness or one for damping.

            Returns:
                Weighted matrices in material axes and their validity.
            """
            full = (axes * diagonal[:, None, :]) @ axes.transpose(0, 2, 1)
            start = field[selected] + 1 + 36 * (m[selected] * offset + left)
            indices = start[:, None, None] + np.arange(36).reshape(6, 6)
            values = packed_params[indices]
            right = packed_params[indices + 36 * (m[selected, None, None] > 1)]
            data = values + weight[:, None, None] * (right - values)
            knots = jnp.concatenate((values, right))
            tol = jnp.max(jnp.abs(knots), axis=(1, 2)) * max(
                1.0e-12, 8 * jnp.finfo(q.dtype).eps
            )
            symmetric = jnp.all(
                jnp.abs(knots - knots.transpose(0, 2, 1)) <= tol[:, None, None]
            )
            passive = jnp.all(jnp.linalg.eigvalsh(knots)[:, 0] >= -tol)
            return full.at[selected].set(
                data * ds[selected, None, None]
            ), symmetric & passive

        stiffness, valid_k = operator(stiffness, 0)
        damping, valid_d = operator(damping, 1)
        valid &= valid_k & valid_d
    material_force = _sectional_force(
        dynamics_layout.motion_traversal.steps[nodes],
        B,
        rotation,
        stiffness,
        damping,
        q,
        v,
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
        material_force,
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
    passive_force = apply_coordinate_impedance(
        dynamics_layout, packed_params, q, v, passive_force, include_preload=True
    )
    joint_armature = (
        jnp.zeros_like(v).at[indices].set(packed_params[fields + layout.ARMATURE])
    )
    return joint_armature, passive_force, valid


def apply_coordinate_impedance(
    dynamics_layout: layout.DynamicsLayout,
    packed_params: Array,
    q: Array,
    v: Array,
    force: Array,
    *,
    include_preload: bool,
) -> Array:
    """Accumulate joint and coupled spring and damper loads.

    Args:
        dynamics_layout: Joint fields and sparse coordinate impedance.
        packed_params: Physical fields.
        q: Displacement vector or columns.
        v: Velocity vector or columns.
        force: Distributed elastic contribution.
        include_preload: Include offsets when evaluating physical loads.

    Returns:
        Generalized passive force or linear response columns.
    """
    indices, _, fields = dynamics_layout.scalar_joint_offsets.T
    impedance = dynamics_layout.coordinate_impedance
    if len(impedance.pairs):
        rows, columns = impedance.pairs.T
        stiffness, damping = jnp.asarray(impedance.coefficients, dtype=q.dtype).T
        loads = (stiffness * q[columns].T + damping * v[columns].T).T
        force = force.at[rows].add(loads, indices_are_sorted=True)
        if include_preload:
            force -= jnp.asarray(impedance.preload, dtype=q.dtype)
    displacement = q[indices].T
    if include_preload:
        displacement -= packed_params[fields + layout.REST]
    loads = (
        packed_params[fields + layout.STIFFNESS] * displacement
        + packed_params[fields + layout.DAMPING] * v[indices].T
    )
    return force.at[indices].add(loads.T)


def passive_matrix(
    dynamics_layout: layout.DynamicsLayout,
    packed_params: Array,
    q: Array,
    v: Array,
    *,
    damping: bool,
) -> tuple[Array, Array]:
    """Evaluate the linear passive response to unit coordinate or velocity inputs.

    Args:
        dynamics_layout: Material and impedance data.
        packed_params: Physical fields in one world.
        q: Stored configuration.
        v: Generalized velocity.
        damping: Select damping instead of stiffness.

    Returns:
        Generalized matrix and validity.
    """
    identity = jnp.eye(v.size, dtype=v.dtype)
    zeros = jnp.zeros_like(identity)
    displacements, speeds = (zeros, identity) if damping else (identity, zeros)
    _, _, _, material_force, valid = _mass_properties(
        dynamics_layout, packed_params, displacements, speeds
    )
    _, axes, _ = dynamics_layout.scalar_joint_offsets.T
    axis = packed_params[axes[:, None] + np.arange(3)]
    valid &= jnp.all(jnp.abs(jnp.linalg.norm(axis, axis=1) - 1) < 1e-5)
    valid &= (
        jnp.isfinite(packed_params).all()
        & jnp.isfinite(q).all()
        & jnp.isfinite(v).all()
    )
    return apply_coordinate_impedance(
        dynamics_layout,
        packed_params,
        displacements,
        speeds,
        material_force,
        include_preload=False,
    ), valid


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

    position = q + dt * v if dt else q
    displacements, speeds = position, v
    if dt:
        if velocity_directions is None:
            velocity_directions = jnp.eye(v.size, dtype=v.dtype)
        displacements = jnp.column_stack((position, dt**2 * velocity_directions))
        speeds = jnp.column_stack((v, dt * velocity_directions))
    mass, com, inertia, material_force, valid = _mass_properties(
        dynamics_layout, packed_params, displacements, speeds
    )
    effective_inertia_correction = None
    if dt:
        effective_inertia_correction = apply_coordinate_impedance(
            dynamics_layout,
            packed_params,
            dt**2 * velocity_directions,
            dt * velocity_directions,
            material_force[:, 1:],
            include_preload=False,
        )
        material_force = material_force[:, 0]
    joint_armature, passive_force, joints_valid = eval_armature_and_passive_terms(
        dynamics_layout, packed_params, position, v, material_force
    )
    valid &= joints_valid
    return (
        mass,
        com,
        inertia,
        passive_force,
        joint_armature,
        valid,
        effective_inertia_correction,
    )
