"""Physical inertia and motion columns at a projected configuration."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array


class SpatialMotionColumns(NamedTuple):
    """Spatial velocity maps kept separate through transport and projection."""

    angular: Array
    """Angular velocities with shape (points, 3, columns)."""
    linear: Array
    """Linear velocities at the same points, in the same axes and column order."""


class DenseInertia(NamedTuple):
    """Physical matrix and center motion maps evaluated during projection."""

    matrix: Array
    """Generalized inertia including armature."""
    columns: Array | SpatialMotionColumns
    """Planar or spatial center maps with one column per system velocity."""


class RecursiveInertia(NamedTuple):
    """Local kinetic blocks and motion maps before implicit corrections and elimination."""

    blocks: Array
    """One physical inertia block per branch, including armature."""
    columns: Array | SpatialMotionColumns
    """Planar or spatial node maps with local velocity columns."""


def project_planar_inertia(
    angular_z: Array, linear_xy: Array, inertia_zz: Array, mass: Array
) -> Array:
    """Accumulate the kinetic contribution of all sites in one planar block.

    Args:
        angular_z: Angular velocity map with shape (sites, columns).
        linear_xy: Center velocity map with shape (sites, 2, columns).
        inertia_zz: Moment of inertia about each center's z axis.
        mass: Mass at each center.

    Returns:
        Inertia in the supplied motion columns, including any boundary motion.
    """
    return jnp.einsum("sn,sm,s->nm", angular_z, angular_z, inertia_zz) + jnp.einsum(
        "sin,sim,s->nm", linear_xy, linear_xy, mass
    )


def project_planar_wrench(
    angular_z: Array, linear_xy: Array, moment_z: Array, force_xy: Array
) -> Array:
    """Project center wrenches onto the motion columns of a planar block.

    Args:
        angular_z: Angular velocity map with shape (sites, columns).
        linear_xy: Center velocity map with shape (sites, 2, columns).
        moment_z: Moment about each center's z axis.
        force_xy: In-plane force at each center with shape (sites, 2).

    Returns:
        Generalized efforts summed over the sites in this block.
    """
    return angular_z.T @ moment_z + jnp.einsum("sin,si->n", linear_xy, force_xy)


def project_spatial_inertia(
    angular: Array,
    linear: Array,
    inertia: Array,
    mass: Array,
    *,
    independent: bool = False,
) -> Array:
    """Project angular and translational inertia with separate reductions.

    Args:
        angular: Angular maps with shape (sites, 3, columns).
        linear: Center velocity maps with the same shape.
        inertia: Center inertia tensor per site in world axes.
        mass: Mass of each site.
        independent: A recursive block with no incoming motion columns.

    Returns:
        Kinetic form without concatenating the two motion maps.
    """

    def contract_sites() -> Array:
        """Project inertia in the original order.

        Returns:
            Angular and translational contributions summed over sites.
        """
        return jnp.einsum("sin,sij,sjm->nm", angular, inertia, angular) + jnp.einsum(
            "s,sin,sim->nm", mass, linear, linear
        )

    def project_momentum() -> Array:
        """Apply site inertia before reducing over sites and axes.

        Returns:
            The kinetic form without a transposed six-component temporary.
        """
        angular_momentum = inertia @ angular
        linear_momentum = mass[:, None, None] * linear
        return jnp.einsum("sin,sim->nm", angular, angular_momentum) + jnp.einsum(
            "sin,sim->nm", linear, linear_momentum
        )

    if angular.dtype != jnp.float64:
        # Preserve the original reduction order for weak motion components.
        return contract_sites()
    if independent:
        # GPU root blocks can avoid allocating a BLAS workspace when XLA
        # chooses the contraction order. The CPU benefits from explicit order.
        return jax.lax.platform_dependent(cpu=project_momentum, default=contract_sites)
    return project_momentum()


def project_spatial_wrench(
    angular: Array, linear: Array, moment: Array, force: Array
) -> Array:
    """Sum center wrenches in generalized coordinates over a block.

    Args:
        angular: Angular maps by site, axis and coordinate.
        linear: Center velocity maps with the same shape.
        moment: Moment at each center.
        force: Force applied at each center.

    Returns:
        Efforts on the boundary and local coordinates.
    """
    return jnp.einsum("sin,si->n", angular, moment) + jnp.einsum(
        "sin,si->n", linear, force
    )
