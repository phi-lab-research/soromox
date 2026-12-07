"""GVS state recurrences composed with shared dynamics differentiation."""

from functools import partial

import jax
import jax.numpy as jnp

from soromox.systems import _dynamics


def terms_jvp(
    primals: _dynamics.TermsPrimals, tangents: _dynamics.TermsTangents
) -> tuple[_dynamics.Terms, _dynamics.Terms]:
    """Use state recurrences; model-parameter directions retain joint autodiff.

    Args:
        primals: GVS model, configuration, and generalized velocity.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Dynamics terms and their directional derivatives.
    """
    robot, q, velocity = primals
    model_direction, dq, dv = tangents
    if (
        _dynamics.has_tangent(model_direction)
        or not robot._supports_analytical_inertia()
    ):
        return _dynamics.ad_terms_jvp(primals, tangents)
    if dq is None and dv is None:
        values = robot._assemble_dynamics_terms(q, velocity)
        return values, jax.tree.map(jnp.zeros_like, values)
    values = robot._dynamics_terms_with_state_pushforward(
        q,
        velocity,
        _dynamics.instantiate(dq, q),
        _dynamics.instantiate(dv, velocity),
    )
    return values[:3], values[3:]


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
