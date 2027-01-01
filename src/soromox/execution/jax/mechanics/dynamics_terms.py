"""System matrices, force components and energies."""

import jax.numpy as jnp
from jax import Array

from ...mechanics import layout
from ...mechanics.queries import ENERGIES
from ...queries import UnsupportedQueryError
from .assembly import assemble
from .mechanical_properties import passive_matrix


def eval_dynamics_term(
    dynamics_layout: layout.DynamicsLayout,
    name: str,
    packed_params: Array,
    q: Array,
    v: Array,
    reference_abscissas: Array,
) -> tuple[Array, Array]:
    """Evaluate one system matrix, passive force component or energy.

    Args:
        dynamics_layout: Tree dynamics layout for the model.
        name: Requested dynamics term.
        packed_params: Packed physical inputs for one world.
        q: Configuration in storage order.
        v: Generalized velocities.
        reference_abscissas: Reference abscissas in this world.

    Returns:
        Matrix or force in velocity order or scalar energy, and a validity flag.

    Raises:
        UnsupportedQueryError: If the requested term has no implementation.
    """

    if name in ENERGIES or name == "coriolis_matrix":
        return assemble(dynamics_layout, name, packed_params, q, v, reference_abscissas)

    def effort(x: Array, speed: Array) -> tuple[Array, Array]:
        """Read a force with its physical checks.

        Args:
            x: Stored configuration.
            speed: Velocity coordinates.

        Returns:
            Generalized force and validity.
        """
        terms, ok = assemble(
            dynamics_layout,
            "passive_force",
            packed_params,
            x,
            speed,
            reference_abscissas,
        )
        return terms.passive_force, ok

    if name in ("stiffness_matrix", "damping_matrix"):
        return passive_matrix(
            dynamics_layout, packed_params, q, v, damping=name == "damping_matrix"
        )
    if name in ("elastic_force", "damping_force"):
        elastic_force, valid = effort(q, jnp.zeros_like(v))
        if name == "elastic_force":
            return elastic_force, valid
        passive_force, passive_valid = effort(q, v)
        return passive_force - elastic_force, valid & passive_valid
    raise UnsupportedQueryError(f"Unknown dynamics term: {name}")
