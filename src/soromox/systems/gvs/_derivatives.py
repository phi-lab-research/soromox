"""GVS state recurrences composed with shared dynamics differentiation."""

from functools import partial

import jax

from soromox.systems import _dynamics


def terms_jvp(
    primals: _dynamics.TermsPrimals, tangents: _dynamics.TermsTangents
) -> tuple[_dynamics.Terms, _dynamics.Terms]:
    """Return dynamics terms and their directional derivatives.

    Args:
        primals: GVS model, configuration, and generalized velocity.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Dynamics terms and their directional derivatives.
    """
    robot = primals[0]
    action = (
        robot._dynamics_terms_with_state_pushforward
        if robot._supports_analytical_inertia()
        else None
    )
    return _dynamics.terms_jvp(primals, tangents, state_action=action)


def forward_dynamics_jvp(
    primals: _dynamics.ForwardPrimals, tangents: _dynamics.ForwardTangents
) -> tuple[jax.Array, jax.Array]:
    """Compose inertial state directions with force and input directions.

    Args:
        primals: GVS model, time, packed state, and optional actuation inputs.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Packed state derivative and its direction, sharing an inertia solve.
    """
    return _dynamics.forward_dynamics_jvp(
        primals,
        tangents,
        terms_action=terms_jvp,
        inertial_state_action=partial(
            _dynamics.inertial_state_action,
            primals[0]._inertial_force_state_pushforward,
        ),
    )


def inverse_dynamics_jvp(
    primals: _dynamics.InversePrimals, tangents: _dynamics.InverseTangents
) -> tuple[jax.Array, jax.Array]:
    """Compose inertial state directions with passive-force directions.

    Args:
        primals: GVS model, configuration, velocity, and acceleration.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Required generalized effort and its direction.
    """
    return _dynamics.inverse_dynamics_jvp(
        primals,
        tangents,
        terms_action=terms_jvp,
        inertial_state_action=partial(
            _dynamics.inertial_state_action,
            primals[0]._inertial_force_state_pushforward,
        ),
    )
