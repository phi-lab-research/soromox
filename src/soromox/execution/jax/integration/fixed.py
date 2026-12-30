"""Differentiable fixed step execution and recording on JAX."""

from functools import partial

import jax
import jax.numpy as jnp

from ...integration import Continuation, Rollout
from ...queries import UnsupportedQueryError
from ...status import OPERATION_IDS
from ..status import make_status, merge_status


def commit(state, proposal, status, out, *, scratch=None):
    """Commit all finite fields together.

    Args:
        state: Last accepted rows.
        proposal: Trial endpoint.
        status: Accumulated diagnostics.
        out: Must be None on JAX.
        scratch: Reserved for mutable backends.

    Returns:
        Accepted rows and status.
    """
    if out is not None:
        raise UnsupportedQueryError("JAX does not accept out")
    invalid = ~jnp.all(
        jnp.isfinite(jnp.concatenate(tuple(proposal._leaves.values()), axis=1)), axis=1
    )
    status = merge_status(status, make_status(invalid, OPERATION_IDS["fixed_step"]))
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
        OPERATION_IDS["fixed_step"],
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

    entry = state
    if count and owner.runtime.has_constraints:
        entry, status = owner.project_trial_state(params, state, status)

    def step(carry, index):
        x, diagnostics, h = carry
        projected = None
        if owner.runtime.has_constraints:
            first, index = index
            # Roll back a failed first step to the original caller input.
            projected = x
            x = jax.tree.map(
                lambda original, current: jnp.where(first, original, current), state, x
            )
        x, diagnostics = owner._advance(
            params, x, control, diagnostics, projected=projected
        )
        h = jax.lax.cond(index >= 0, lambda: save(h, x, index), lambda: h)
        return (x, diagnostics, h), None

    indices = jnp.asarray(slots[1:])
    schedule = (
        (jnp.arange(count) == 0, indices) if owner.runtime.has_constraints else indices
    )
    (last, status, history), _ = jax.lax.scan(step, (entry, status, history), schedule)
    return Rollout(
        history.time[:, :, 0], history, Continuation(owner, last, status.code == 0)
    ), status
