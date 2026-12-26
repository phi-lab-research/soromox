# ruff: noqa: UP018
"""Solve the unconstrained manipulator equation on the device."""

import warp as wp

from .assembly import Terms
from .kinematics import Mat6, Vec6d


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
def eval_forward_dynamics(terms: Terms, tau: Vec6d, n: int) -> Vec6d:
    """Factor the active inertia block and solve for acceleration.

    Args:
        terms: Generalized inertia and compensation forces.
        tau: Applied generalized effort.
        n: Number of active coordinates, at most six.

    Returns:
        Generalized acceleration with a NaN in the first slot on singularity.
    """
    M = terms.inertia_matrix
    b = tau - terms.coriolis_force - terms.gravity_force - terms.passive_force
    L = Mat6()
    x = Vec6d()
    for i in range(n):
        t = b[i]
        for j in range(i + 1):
            d = M[i, j]
            for k in range(j):
                d -= L[i, k] * L[j, k]
            if i == j:
                if d <= wp.float64(0.0):
                    x[0] = wp.float64(wp.nan)
                    return x
                L[i, i] = wp.sqrt(d)
            else:
                L[i, j] = d / L[j, j]
                t -= L[i, j] * x[j]
        x[i] = t / L[i, i]
    for ii in range(n):
        i = n - ii - 1
        t = x[i]
        for j in range(i + 1, n):
            t -= L[j, i] * x[j]
        x[i] = t / L[i, i]
    return x
