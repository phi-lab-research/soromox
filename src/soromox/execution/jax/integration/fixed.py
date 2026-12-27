"""Differentiable fixed step execution and recording on JAX."""

from functools import partial

import jax
import jax.numpy as jnp

from ...arrays import State
from ...integration import Continuation, Rollout
from ...integration.fixed import RK4_WEIGHTS
from ...queries import UnsupportedQueryError
from ..status import make_status, merge_status

jax.tree_util.register_dataclass(
    Continuation,
    data_fields=["state", "valid", "solver_state"],
    meta_fields=["signature"],
)


def advance(state, dt, stages, weights, *, elapsed, semi_implicit=False, out=None):
    """Apply stage weights to the original state.

    Args:
        state: Start of step.
        dt: Full step duration.
        stages: Coupled derivatives available so far.
        weights: Coefficients for the current trial or final update.
        elapsed: Time offset from the initial state in seconds.
        semi_implicit: Retract with updated velocity.
        out: Must be None on JAX.

    Returns:
        Trial state in native precision.
    """

    if out is not None:
        raise UnsupportedQueryError("JAX does not accept out")

    def add(x, i):
        if weights == RK4_WEIGHTS:
            a, b, c, d = stages
            return x + (dt / 6) * (a[i] + 2 * (b[i] + c[i]) + d[i])
        for weight, stage in zip(weights, stages, strict=True):
            if weight:
                x = x + (dt * weight) * stage[i]
        return x

    v = add(state.v, 1)
    values = {
        "q": state.q + dt * v if semi_implicit else add(state.q, 0),
        "v": v,
        "time": state.time + elapsed,
        "actuator_state": add(state.actuator_state, 2),
    }
    return State(state.runtime, {key: values[key[2]] for key in state._leaves})


def commit(state, proposal, status, out, *, scratch=None):
    """Commit all finite fields together.

    Args:
        state: Last accepted rows.
        proposal: Trial endpoint.
        status: Accumulated diagnostics.
        scratch: Reserved for mutable backends.
        out: Must be None on JAX.

    Returns:
        Accepted rows and status.
    """
    if out is not None:
        raise UnsupportedQueryError("JAX does not accept out")
    invalid = ~jnp.all(
        jnp.isfinite(jnp.concatenate(tuple(proposal._leaves.values()), axis=1)), axis=1
    )
    status = merge_status(status, make_status(invalid, 11))
    return jax.tree.map(
        lambda old, new: jnp.where(status.code[:, None] == 0, new, old), state, proposal
    ), status


@partial(jax.jit, static_argnames=("owner", "count", "ids"))
def rollout(owner, params, state, control, count, ids, valid):
    """Compile one scan per integrator, schedule and operand signature.

    Only the bound integrator and save schedule are static. The physical
    parameters, initial conditions, commands and restart mask stay dynamic.

    Args:
        owner: Bound integrator.
        params: Physical parameters.
        state: Initial state.
        control: Held commands.
        count: Integration steps.
        ids: Saved endpoints.
        valid: Optional restart mask.

    Returns:
        History, continuation and status.
    """
    status = make_status(
        jnp.zeros(owner.runtime.num_worlds, dtype=jnp.int32)
        if valid is None
        else ~valid,
        11,
    )
    slots = [-1] * (count + 1)
    for slot, i in enumerate(ids):
        slots[i] = slot
    history = jax.tree.map(
        lambda x: jnp.zeros((x.shape[0], len(ids), x.shape[1]), dtype=x.dtype), state
    )

    def save(history, x, index):
        return jax.tree.map(lambda h, v: h.at[:, index].set(v), history, x)

    if ids[0] == 0:
        history = save(history, state, 0)

    def step(carry, index):
        x, diagnostics, h = carry
        x, diagnostics = owner._advance(params, x, control, diagnostics)
        h = jax.lax.cond(index >= 0, lambda: save(h, x, index), lambda: h)
        return (x, diagnostics, h), None

    (last, status, history), _ = jax.lax.scan(
        step, (state, status, history), jnp.asarray(slots[1:])
    )
    return Rollout(
        history.time[:, :, 0], history, Continuation(owner, last, status.code == 0)
    ), status
