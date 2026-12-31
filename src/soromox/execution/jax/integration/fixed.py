"""Differentiable fixed step execution and recording on JAX."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

from ...arrays import Control, Parameters, State
from ...constraints import InitialConstraintResponse, is_unilateral
from ...integration import Continuation, Rollout
from ...integration.fixed import FixedStepIntegrator
from ...queries import UnsupportedQueryError
from ...status import OPERATION_IDS, Status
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
def rollout(
    owner: FixedStepIntegrator,
    params: Parameters,
    state: State,
    control: Control | None,
    count: int,
    ids: tuple[int, ...],
    valid: jax.Array | None,
) -> tuple[Rollout, Status]:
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
    runtime = owner.runtime
    if isinstance(runtime.device, NamedSharding):
        if any(
            x.runtime is not runtime for x in (params, state, control) if x is not None
        ):
            raise ValueError("Rollout inputs must belong to the mesh runtime")
        # Keep the global layout, including mounts and closure endpoints.
        # XLA partitions the scan and handles uneven rows internally.
        rows = NamedSharding(runtime.device.mesh, PartitionSpec("world"))

        def partition(value: jax.Array) -> jax.Array:
            """Partition independent world rows and replicate singleton inputs.

            Args:
                value: One numeric field with a leading world axis.

            Returns:
                The same global array with its placement specified for the scan.
            """
            return jax.lax.with_sharding_constraint(
                value, rows if value.shape[0] > 1 else runtime.device
            )

        params, state, control, valid = jax.tree.map(
            partition, (params, state, control, valid)
        )

    status = make_status(
        jnp.zeros(owner.runtime.num_worlds, dtype=jnp.int32)
        if valid is None
        else ~valid,
        OPERATION_IDS["fixed_step"],
    )

    def save(history: State, current: State, index: int | jax.Array) -> State:
        """Write a requested state to the trajectory.

        Args:
            history: Saved fields with world and sample axes.
            current: Last accepted state in each world.
            index: Destination on the sample axis.

        Returns:
            History with one updated sample.
        """
        return jax.tree.map(lambda h, v: h.at[:, index].set(v), history, current)

    # The accepted endpoint already lives in the scan carry. With only
    # that sample requested, no slot table or history belongs in the loop.
    history = None
    indices = None
    if ids != (count,):
        slots = [-1] * count
        for slot, tick in enumerate(ids):
            if tick:
                slots[tick - 1] = slot
        indices = jnp.asarray(slots)
        history = jax.tree.map(
            lambda x: jnp.zeros((x.shape[0], len(ids), x.shape[1]), dtype=x.dtype),
            state,
        )
        if ids[0] == 0:
            history = save(history, state, 0)

    entry = state
    use_implicit_layout = owner.uses_implicit_passive_forces
    inertia = None
    if count and owner.runtime.has_constraints:
        rows = owner.runtime.constraint_owners[owner.runtime.models[0]]
        # Only bilateral projection guarantees a physical solve at each
        # accepted endpoint. No data survives a restart or crosses an event.
        retain = (
            count > 1 and state.v.shape[1] > 1 and not any(map(is_unilateral, rows))
        )
        initial = (
            InitialConstraintResponse(use_implicit_layout=use_implicit_layout)
            if retain
            else None
        )
        entry, status = owner.project_trial_state(
            params, state, status, projected_inertia_cache=initial
        )
        if initial is not None:
            inertia = initial.inertia

    def step(carry, index):
        x, diagnostics, h, physical = carry
        projected_inertia_cache = (
            InitialConstraintResponse(
                inertia=physical, use_implicit_layout=use_implicit_layout
            )
            if physical is not None
            else None
        )
        projected = None
        if owner.runtime.has_constraints:
            first, index = index
            # Roll back a failed first step to the original caller input.
            projected = x
            x = jax.tree.map(
                lambda original, current: jnp.where(first, original, current), state, x
            )
        x, diagnostics = owner._advance(
            params,
            x,
            control,
            diagnostics,
            projected=projected,
            projected_inertia_cache=projected_inertia_cache,
        )
        if index is not None:
            h = jax.lax.cond(index >= 0, lambda: save(h, x, index), lambda: h)
        if projected_inertia_cache is not None:
            # Failed rows keep their previous state and cannot commit trial inertia.
            physical = jax.tree.map(
                lambda new, old: jnp.where(
                    (diagnostics.code == 0).reshape((-1,) + (1,) * (old.ndim - 1)),
                    new,
                    old,
                ),
                projected_inertia_cache.inertia,
                physical,
            )
        return (x, diagnostics, h, physical), None

    schedule = (
        (jnp.arange(count) == 0, indices) if owner.runtime.has_constraints else indices
    )
    (last, status, history, _), _ = jax.lax.scan(
        step, (entry, status, history, inertia), schedule, length=count
    )
    if history is None:
        history = jax.tree.map(lambda value: value[:, None, :], last)
    return Rollout(
        history.time[:, :, 0], history, Continuation(owner, last, status.code == 0)
    ), status
