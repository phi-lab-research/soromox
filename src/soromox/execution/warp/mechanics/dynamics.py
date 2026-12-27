"""Solve the unconstrained manipulator equation on the device."""

import warp as wp

from ..math.linear_algebra import cholesky_solve
from ..math.spatial import Vec6d
from .assembly import Terms


@wp.func
def eval_inverse_dynamics(terms: Terms, acceleration: Vec6d) -> Vec6d:
    """Compute the effort needed for a prescribed acceleration.

    Args:
        terms: Generalized inertia and compensation forces.
        acceleration: Prescribed generalized acceleration.

    Returns:
        Total generalized effort before actuator allocation.
    """
    return (
        terms.inertia_matrix * acceleration
        + terms.coriolis_force
        + terms.gravity_force
        + terms.passive_force
    )


@wp.func
def eval_forward_dynamics(terms: Terms, tau: Vec6d, num_dofs: int) -> Vec6d:
    """Factor the active inertia block and solve for acceleration.

    Args:
        terms: Generalized inertia and compensation forces.
        tau: Applied generalized effort.
        num_dofs: Number of active coordinates, at most six.

    Returns:
        Generalized acceleration with a NaN in the first slot on singularity.
    """
    rhs = tau - terms.coriolis_force - terms.gravity_force - terms.passive_force
    return cholesky_solve(terms.inertia_matrix, rhs, num_dofs)
