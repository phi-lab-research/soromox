"""Physical inertia and motion columns at a projected configuration."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array


class DenseInertia(NamedTuple):
    """Physical matrix and center motion maps evaluated during projection."""

    matrix: Array
    """Generalized inertia including armature."""
    columns: Array
    """Center motion maps (sites, 3, dofs) in the plane or (sites, 6, dofs) in space."""


class RecursiveInertia(NamedTuple):
    """Local kinetic blocks and motion maps before implicit corrections and elimination."""

    blocks: Array
    """One physical inertia block per branch, including armature."""
    columns: Array
    """Node motion maps with three planar or six spatial rows and local columns."""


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


def project_spatial_inertia_components(
    angular: Array, linear: Array, inertia: Array, mass: Array
) -> Array:
    """Project angular and translational inertia with separate reductions.

    Args:
        angular: Angular maps with shape (sites, 3, columns).
        linear: Center velocity maps with the same shape.
        inertia: Center inertia tensor per site in world axes.
        mass: Mass of each site.

    Returns:
        Kinetic form without concatenating the two motion maps.
    """
    return jnp.einsum("sin,sij,sjm->nm", angular, inertia, angular) + jnp.einsum(
        "s,sin,sim->nm", mass, linear, linear
    )


def project_spatial_inertia(columns: Array, inertia: Array, mass: Array) -> Array:
    """Accumulate spatial inertia without materializing a matrix per site.

    Args:
        columns: Angular and center velocity maps with shape (sites, 6, columns).
        inertia: Center inertia tensors in world axes, one per site.
        mass: Mass at each center.

    Returns:
        Kinetic form in the supplied motion columns.
    """
    angular, linear = columns[:, :3], columns[:, 3:]
    # Keep separate reductions in single precision. Combining them changes
    # the rounding of weak bending modes before the inertia solve.
    if angular.dtype != jnp.float64:
        return project_spatial_inertia_components(angular, linear, inertia, mass)
    # Sum angular and linear momentum in one contraction over all sites.
    momentum = jnp.concatenate(
        (inertia @ angular, mass[:, None, None] * linear), axis=1
    )
    return jnp.einsum("sin,sim->nm", columns, momentum)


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
