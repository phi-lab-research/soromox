"""Capture a fixed number of integration steps on a CUDA stream."""

from collections.abc import Callable

import warp as wp

from ....arrays import Control, Parameters, State
from ....integration.fixed import FixedStepIntegrator
from ... import groups
from ...integration.fixed import (
    copy_state,
    step_index,
    working_state,
)
from ...status import WarpStatus
from .. import commands
from ..binding import BoundOperation, bind
from .graph import CudaGraph


def _prepare_cuda_capture_restore(
    state: State, backups: commands.FieldTables
) -> tuple[Callable, ...]:
    """Save the entry state before warming the second step direction.

    Args:
        state: Input buffers reused as destinations during warmup.
        backups: Owner of the temporary state buffers and restore descriptors.

    Returns:
        Commands to restore all input fields, including after failed warmup.
    """
    run = state.runtime
    packed = []
    single = set(run.groups)
    if groups.can_group(run):
        for group in groups.partition(run):
            if len(group.spans) > 1:
                packed.append((group, group.pack(state)))
                single.difference_update(group.spans)
    copies = [
        (x, wp.clone(x))
        for (model, _, _), x in state._leaves.items()
        if model in single and x.size
    ]
    with commands.prepare(backups) as restore:
        for group, saved in packed:
            group.pack(state, reverse=saved, write_back=True)
        for dest, source in copies:
            commands.copy(dest, source)
    return tuple(restore)


def capture_cuda_steps(
    owner: FixedStepIntegrator,
    params: Parameters,
    state: State,
    control: Control | None,
    steps: int,
    status: WarpStatus,
) -> CudaGraph:
    """Warm alternating buffers and restore the initial state before capture.

    Args:
        owner: Fixed method and duration.
        params: Bound parameters.
        state: Entry and accepted state.
        control: Held commands.
        steps: Number of steps per submission.
        status: Diagnostics shared by both directions.

    Returns:
        A graph that continues from the last accepted state on each launch.
    """
    owner.runtime._check_live()
    if not isinstance(state, State) or state.runtime is not owner.runtime:
        raise ValueError("Expected state from this runtime")
    public = state
    if owner.runtime.dtype == "float32":
        state = working_state(public)
        copy_state(public, state)
    scratch = type(state)(
        owner.runtime, {k: wp.empty_like(x) for k, x in state._leaves.items()}
    )
    forward = bind(owner, params, state, control, out=scratch, status=status)
    bindings = [forward]
    if steps > 1:
        bindings.append(
            bind(
                owner,
                params,
                scratch,
                control,
                out=state,
                status=status,
                entry_projected=owner.runtime.has_constraints,
            )
        )
    if steps > 2 and owner.runtime.has_constraints:
        bindings.append(
            bind(
                owner,
                params,
                state,
                control,
                out=scratch,
                status=status,
                entry_projected=True,
            )
        )
    # Prepare all restore commands before warmup can overwrite the input.
    backups = commands.FieldTables()
    restore = (
        _prepare_cuda_capture_restore(state, backups)
        if steps > 1 and public is state
        else ()
    )
    try:
        for operation in bindings:
            operation.warmup()
    finally:
        for call in restore:
            call()
        status.clear()
    sequence = tuple(bindings[step_index(i, len(bindings))] for i in range(steps))
    if public is state:
        return forward._capture_cuda_graph(sequence, continue_in_place=True)
    # Keep the user buffers at the graph boundary. Replay must read edits
    # to the original state and validate the original storage addresses.
    tables = commands.FieldTables()
    with commands.prepare(tables) as calls:
        commands.retain(bindings)
        copy_state(public, state)
        for operation in sequence:
            calls.extend(operation._calls)
        copy_state(sequence[-1].out, public)
    bound = BoundOperation(
        owner.runtime,
        calls,
        tables,
        (params, public, control),
        public,
        status=status,
        integrator=owner,
    )
    # The step kernels were warmed above and both casts are bound.
    bound._warm = True
    return bound._capture_cuda_graph((bound,), continue_in_place=True)
