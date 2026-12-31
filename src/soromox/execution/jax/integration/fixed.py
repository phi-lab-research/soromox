"""Differentiable fixed step execution and recording on JAX."""

from dataclasses import replace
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
from ..devices import primary_device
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
    if isinstance(owner.runtime.device, NamedSharding):
        return _mesh_rollout(owner, params, state, control, count, ids, valid)
    return _scan(owner, params, state, control, count, ids, valid)


def _mesh_rollout(
    owner: FixedStepIntegrator,
    params: Parameters,
    state: State,
    control: Control | None,
    count: int,
    ids: tuple[int, ...],
    valid: jax.Array | None,
) -> tuple[Rollout, Status]:
    """Partition the entire scan and trim the padded last shard.

    Args:
        owner: Integrator bound to a local world mesh.
        params: Physical fields, shared or world specific.
        state: Initial world rows.
        control: Held commands, if supplied.
        count: Number of steps.
        ids: Endpoint indices to record.
        valid: Optional global restart mask.

    Returns:
        Samples, checkpoint and diagnostics in the original world order.
    """
    runtime = owner.runtime
    mesh = runtime.device.mesh
    worlds = runtime.num_worlds
    padding = -worlds % mesh.size
    device = primary_device(runtime.device)
    local = runtime.models[0].prepare(
        backend="jax",
        dtype=runtime.dtype,
        num_worlds=(worlds + padding) // mesh.size,
        device=f"{device.platform}:{jax.local_devices(backend=device.platform).index(device)}",
        forward_dynamics_solver=runtime.forward_dynamics_solver,
    )
    solver = replace(owner, runtime=local)

    def pad(value: jax.Array) -> jax.Array:
        """Repeat the last physical row for unused lanes.

        Args:
            value: World data or a broadcast field.

        Returns:
            Evenly divisible rows or the shared field.
        """
        if not padding or value.shape[0] == 1:
            return value
        return jnp.concatenate((value, jnp.repeat(value[-1:], padding, axis=0)))

    def advance(
        fields: Parameters,
        initial: State,
        commands: Control | None,
        mask: jax.Array | None,
    ) -> tuple[Rollout, Status]:
        """Run one independent partition with local world indices.

        Args:
            fields: Local or shared model parameters.
            initial: Local state rows.
            commands: Local or shared control inputs.
            mask: Local checkpoint validity.

        Returns:
            Local results with the original runtime and integrator identity.
        """
        result, status = _scan(
            solver,
            Parameters(local, fields._leaves),
            State(local, initial._leaves),
            None if commands is None else Control(local, commands._leaves),
            count,
            ids,
            mask,
        )
        checkpoint = result.continuation
        return Rollout(
            result.times,
            State(runtime, result.state._leaves),
            Continuation(
                owner, State(runtime, checkpoint.state._leaves), checkpoint.valid
            ),
        ), status

    if any(x.runtime is not runtime for x in (params, state, control) if x is not None):
        raise ValueError("Rollout inputs must belong to the mesh runtime")
    rows = PartitionSpec("world")
    operands = jax.tree.map(pad, (params, state, control, valid))
    specs = jax.tree.map(
        lambda x: PartitionSpec() if x.shape[0] == 1 else rows, operands
    )
    # Constant direction vectors are replicated while their primals vary by
    # world. Every result has a world axis, so no replication proof is needed.
    mapped = jax.shard_map(
        advance, mesh=mesh, in_specs=specs, out_specs=rows, check_vma=False
    )
    result, status = jax.tree.map(lambda x: x[:worlds], mapped(*operands))
    return result, replace(status, world_id=jnp.arange(worlds, dtype=jnp.int32))


def _scan(
    owner: FixedStepIntegrator,
    params: Parameters,
    state: State,
    control: Control | None,
    count: int,
    ids: tuple[int, ...],
    valid: jax.Array | None,
) -> tuple[Rollout, Status]:
    """Integrate a batch of independent worlds on one device.

    Args:
        owner: Local integrator.
        params: Physical fields.
        state: Initial state.
        control: Held commands.
        count: Step count.
        ids: Recorded endpoint indices.
        valid: Optional restart mask.

    Returns:
        History, continuation and per-world diagnostics.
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

    indices = jnp.asarray(slots[1:])
    schedule = (
        (jnp.arange(count) == 0, indices) if owner.runtime.has_constraints else indices
    )
    (last, status, history, _), _ = jax.lax.scan(
        step, (entry, status, history, inertia), schedule
    )
    return Rollout(
        history.time[:, :, 0], history, Continuation(owner, last, status.code == 0)
    ), status
