"""Project distributed and attached inertias through a tree of motion increments."""

import jax
import jax.numpy as jnp
from jax import Array

from ...mechanics import DynamicsTerms, layout
from ...mechanics.queries import ENERGY_COMPONENTS, TERM_NAMES
from ...queries import UnsupportedQueryError
from .inertia import (
    DenseInertia,
    project_planar_inertia,
    project_planar_wrench,
    project_spatial_inertia,
)
from .kinematics import eval_frame_motion
from .mechanical_properties import mechanical_properties
from .motion import eval_coriolis_columns, eval_mass_motion


# Reduced precision projections can erase small positive inertia pivots
# before the dense solve, especially on compliant branches with heavy tips.
@jax.default_matmul_precision("highest")
def assemble(
    dynamics_layout: layout.DynamicsLayout,
    name: str,
    packed_params: Array,
    q: Array,
    v: Array,
    reference_abscissas: Array,
    *,
    dt: float = 0.0,
    physical_inertia: DenseInertia | None = None,
    retain_inertia: bool = False,
) -> tuple[DynamicsTerms[Array] | Array | DenseInertia, Array]:
    """Assemble compensation efforts, generalized inertia or a scalar energy.

    Args:
        dynamics_layout: Tree dynamics layout.
        name: Individual term or combined solve.
        packed_params: One world of physical inputs.
        q: Generalized coordinates.
        v: Generalized velocities.
        reference_abscissas: Attachment locations in meters or link fractions for this world.
        dt: Implicit passive interval in seconds, or zero.
        physical_inertia: Physical matrix and motion columns at the accepted pose.
        retain_inertia: Return physical inertia and columns for the next stage.

    Returns:
        Mechanical terms, retained inertia or scalar energy and the domain check.

    Raises:
        UnsupportedQueryError: If no dynamics assembly is defined for the query.
    """
    components = ENERGY_COMPONENTS.get(name)
    coupled = name in ("dynamics_terms", "forward_dynamics")
    if (
        components is None
        and not coupled
        and name not in TERM_NAMES
        and name not in ("static_residual", "coriolis_matrix")
    ):
        raise UnsupportedQueryError(f"Unknown dynamics assembly: {name}")
    uses_quaternion_base = q.size != v.size
    physical = q
    q = q[1:] if uses_quaternion_base else q
    (
        mass,
        com,
        inertia,
        passive_force,
        joint_armature,
        valid,
        effective_inertia_correction,
    ) = mechanical_properties(dynamics_layout, packed_params, q, v, dt)
    valid &= (
        jnp.isfinite(packed_params).all()
        & jnp.isfinite(physical).all()
        & jnp.isfinite(v).all()
    )

    if components is not None:
        energy = jnp.zeros((), dtype=v.dtype)
        if "elastic" in components:
            indices, _, fields = dynamics_layout.scalar_joint_offsets.T
            impedance = dynamics_layout.coordinate_impedance
            coordinate_preload = (
                jnp.asarray(impedance.preload, dtype=q.dtype)
                .at[indices]
                .add(
                    packed_params[fields + layout.STIFFNESS]
                    * packed_params[fields + layout.REST]
                )
            )
            elastic_energy_offset = (
                dynamics_layout.elastic_energy_offset
                + 0.5
                * jnp.sum(
                    packed_params[fields + layout.STIFFNESS]
                    * packed_params[fields + layout.REST] ** 2
                )
            )
            damping_force = jnp.zeros_like(v)
            if len(impedance.pairs):
                rows, columns = impedance.pairs.T
                damping = jnp.asarray(impedance.coefficients[:, 1], dtype=v.dtype)
                damping_force = damping_force.at[rows].add(
                    damping * v[columns], indices_are_sorted=True
                )
            damping_force = damping_force.at[indices].add(
                packed_params[fields + layout.DAMPING] * v[indices]
            )
            energy += (
                0.5 * q @ (passive_force - damping_force - coordinate_preload)
                + elastic_energy_offset
            )
        if "kinetic" in components or "gravitational" in components:
            kinetic = "kinetic" in components
            records, ok = eval_frame_motion(
                dynamics_layout.mass_traversal,
                packed_params,
                physical,
                reference_abscissas,
                directions=v[:, None] if kinetic else None,
            )
            valid &= ok
            rotation = records[:, :3, :3]
            offset = (rotation @ com[..., None])[..., 0]
            position = (records[:, 3] if kinetic else records[:, :3, 3]) + offset
        if "kinetic" in components:
            omega = (rotation.mT @ records[:, 4, :, None])[..., 0]
            linear = records[:, 5] + jnp.cross(records[:, 4], offset)
            energy += 0.5 * (
                jnp.einsum("si,sij,sj->", omega, inertia, omega)
                + jnp.einsum("s,si,si->", mass, linear, linear)
                + joint_armature @ (v**2)
            )
        if "gravitational" in components:
            energy -= mass @ (position @ packed_params[:3])
        return energy, valid

    if name == "coriolis_matrix":
        rotation, columns, mixed, ok = eval_coriolis_columns(
            dynamics_layout.mass_traversal,
            packed_params,
            physical,
            v,
            reference_abscissas,
            com,
        )
        angular = columns[:, :3]
        tensor = rotation @ inertia @ rotation.mT
        spin = angular @ v
        momentum = (tensor @ spin[..., None])[..., 0]
        # Symmetric product for omega cross (I omega). Each column pairs
        # the physical velocity with a unit generalized velocity.
        moment = (
            tensor @ mixed[:, :3]
            + 0.5
            * (
                jnp.cross(spin[:, None], (tensor @ angular).mT)
                + jnp.cross(angular.mT, momentum[:, None])
            ).mT
        )
        return (
            jnp.einsum("sin,sim->nm", angular, moment)
            + jnp.einsum(
                "sin,sim->nm", columns[:, 3:], mass[:, None, None] * mixed[:, 3:]
            ),
            valid & ok,
        )

    matrix = (
        jnp.diag(joint_armature)
        if physical_inertia is None
        else physical_inertia.matrix
    )
    if effective_inertia_correction is not None:
        matrix += effective_inertia_correction
    coriolis = jnp.zeros_like(v)
    gravity = jnp.zeros_like(v)
    if name == "passive_force":
        return DynamicsTerms(matrix, coriolis, gravity, passive_force), valid

    frames, columns, acceleration, ok = eval_mass_motion(
        dynamics_layout.mass_traversal,
        packed_params,
        physical,
        v,
        reference_abscissas,
        com,
        compute_bias=coupled or name == "coriolis_force",
        retained_columns=None if physical_inertia is None else physical_inertia.columns,
    )
    valid &= ok
    if dynamics_layout.supports_planar_inertia:
        angular, linear = columns[:, :1], columns[:, 1:]
    else:
        angular, linear = columns
    gravity = -jnp.einsum("s,sin,i->n", mass, linear, packed_params[: linear.shape[1]])
    if name == "static_residual":
        return DynamicsTerms(matrix, coriolis, gravity, passive_force), valid
    if dynamics_layout.supports_planar_inertia:
        angular_z, linear_xy = angular[:, 0], linear
        inertia_zz = inertia[:, 2, 2]
        if physical_inertia is None:
            matrix += project_planar_inertia(angular_z, linear_xy, inertia_zz, mass)
        if acceleration is not None:
            coriolis = project_planar_wrench(
                angular_z,
                linear_xy,
                inertia_zz * acceleration[:, 0],
                mass[:, None] * acceleration[:, 1:],
            )
    elif name != "gravity_force":
        rotation = frames[:, :3, :3]
        world = rotation @ inertia @ rotation.transpose(0, 2, 1)
        if physical_inertia is None:
            matrix += project_spatial_inertia(angular, linear, world, mass)
        if acceleration is not None:
            omega = angular @ v
            moment = jnp.einsum("sij,sj->si", world, acceleration[:, :3]) + jnp.cross(
                omega, jnp.einsum("sij,sj->si", world, omega)
            )
            coriolis = jnp.einsum("sin,si->n", angular, moment) + jnp.einsum(
                "s,sin,si->n", mass, linear, acceleration[:, 3:]
            )
    if retain_inertia:
        return DenseInertia(matrix, columns), valid
    return DynamicsTerms(matrix, coriolis, gravity, passive_force), valid
