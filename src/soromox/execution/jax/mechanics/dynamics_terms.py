"""Controller matrices, force components and energies."""

import jax
import jax.numpy as jnp
from jax import Array

from ...mechanics import layout
from ...mechanics.queries import ENERGIES
from ...queries import UnsupportedQueryError
from .assembly import assemble
from .configuration import configuration_rate_matrix


def eval_dynamics_term(
    plan: layout.Dynamics, name: str, params: Array, q: Array, v: Array, grid: Array
) -> tuple[Array, Array]:
    """Evaluate one controller matrix, passive force component or energy.

    Args:
        plan: Serial dynamics layout for the model.
        name: Requested dynamics term.
        params: Packed physical inputs for one world.
        q: Configuration in storage order.
        v: Generalized velocities.
        grid: Material coordinates in this world.

    Returns:
        Matrix or force in velocity order or scalar energy, and a validity flag.

    Raises:
        UnsupportedQueryError: If the requested term has no implementation.
    """

    if name in ENERGIES:
        return assemble(plan, name, params, q, v, grid)

    def effort(x: Array, speed: Array) -> tuple[Array, Array]:
        """Read a force with its physical checks.

        Args:
            x: Stored configuration.
            speed: Velocity coordinates.

        Returns:
            Generalized force and validity.
        """
        key = "coriolis_force" if name == "coriolis_matrix" else "passive_force"
        terms, ok = assemble(plan, key, params, x, speed, grid)
        return getattr(terms, key), ok

    if name == "stiffness_matrix":
        stiffness, valid = jax.jacfwd(effort, has_aux=True)(q, v)
        if q.size != v.size:
            stiffness = stiffness @ configuration_rate_matrix(q)
        return stiffness, valid
    if name in ("damping_matrix", "coriolis_matrix"):
        matrix, valid = jax.jacfwd(effort, argnums=1, has_aux=True)(q, v)
        return (0.5 * matrix if name == "coriolis_matrix" else matrix), valid
    if name in ("elastic_force", "damping_force"):
        elastic, valid = effort(q, jnp.zeros_like(v))
        if name == "elastic_force":
            return elastic, valid
        passive, passive_valid = effort(q, v)
        return passive - elastic, valid & passive_valid
    raise UnsupportedQueryError(f"Unknown dynamics term: {name}")
