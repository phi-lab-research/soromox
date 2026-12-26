"""Validate and launch mechanical queries in Warp model groups."""

from math import prod
from typing import Any

import warp as wp

from .... import model as sm
from ... import mechanics as mech
from ...arrays import Control, Parameters, State
from ...mechanics import DynamicsTerms
from ...runtime import ModelRuntime
from ..status import WarpStatus
from . import kernels
from .workspace import Workspace, _Buffers, allocate_output, allocate_workspace


def _launch(
    group: _Buffers,
    params: Parameters,
    state: State,
    vector: Any,
    output: Any,
    operation: int,
    global_codes: wp.array,
) -> None:
    """Refresh operands and evaluate a single homogeneous group.

    Args:
        group: Workspace for the current group.
        params: Physical fields on the runtime device.
        state: State for all worlds.
        vector: Load or desired acceleration, global or keyed by model.
        output: Validated group destination.
        operation: Mechanical operation ID.
        global_codes: Diagnostic scratch in global world order.

    Returns:
        None. Enqueue writes to output and global_codes on the current stream.
    """
    model = group.layout.model
    device = group.packed.device
    n = model.num_generalized_velocities
    count = len(group.layout.world_ids)
    first = 0

    def put(value: wp.array, global_rows: bool = False) -> None:
        """Append a field to the workspace.

        Args:
            value: Native field with one shared row or one row per world.
            global_rows: Gather by global ID instead of local group index.

        Returns:
            None. Write the next columns and advance the offset.
        """
        nonlocal first
        width = prod(value.shape[1:])
        wp.launch(
            kernels.pack,
            dim=(count, width),
            inputs=[
                value.flatten(),
                width,
                first,
                value.shape[0] == 1,
                group.rows,
                global_rows,
            ],
            outputs=[group.packed],
            device=device,
        )
        first += width

    for key in group.layout.fields:
        put(params._leaves[key])
    offset = first
    put(state[model].q)
    put(state[model].v)
    if vector is None:
        group.packed[:, first:].zero_()
    elif isinstance(vector, dict):
        put(vector[model])
    else:
        put(vector, True)
    wp.launch(
        kernels.evaluate,
        dim=count,
        inputs=[
            group.packed,
            offset,
            n,
            group.active,
            group.tip,
            group.sites,
            group.coupling,
            operation,
        ],
        outputs=[group.result, group.codes],
        device=device,
    )
    wp.launch(
        kernels.scatter_codes,
        dim=count,
        inputs=[group.rows, group.codes],
        outputs=[global_codes],
        device=device,
    )
    offset = 0
    for dest in _arrays(output):
        width = prod(dest.shape[1:])
        source = group.result[:, offset : offset + width]
        target = dest.reshape((count, width))
        if dest.dtype == wp.float64:
            wp.copy(target, source)
        else:
            wp.launch(
                kernels.narrow,
                dim=source.shape,
                inputs=[source],
                outputs=[target],
                device=device,
            )
        offset += width


def _arrays(value: Any) -> tuple:
    """List arrays or shapes in the same order as the kernel output.

    Args:
        value: Single field or named dynamics terms.

    Returns:
        One field or the four fields in declaration order.
    """
    if isinstance(value, DynamicsTerms):
        return tuple(getattr(value, key) for key in mech.TERM_NAMES)
    return (value,)


def _storage(array: wp.array) -> tuple[int, int]:
    """Locate a contiguous numeric buffer.

    Args:
        array: Validated single or double precision array.

    Returns:
        First device address and exclusive upper bound in bytes.
    """
    return array.ptr, array.ptr + array.size * (8 if array.dtype == wp.float64 else 4)


def resolve(run: ModelRuntime, name: str) -> Any:
    """Bind a validated native operation.

    Args:
        run: Prepared runtime.
        name: Query name.

    Returns:
        Callable that refreshes the workspace and returns the original destination.
    """
    operation = mech.OPERATIONS.index(name) + 1

    def evaluate(
        params: Parameters,
        state: State,
        argument: Any = None,
        *,
        target: sm.Frame | dict | None = None,
        control: Control | None = None,
        tau: wp.array | dict | None = None,
        acceleration: wp.array | dict | None = None,
        out: Any = None,
        workspace: Workspace | None = None,
        status: WarpStatus | None = None,
    ) -> tuple[Any, WarpStatus]:
        """Validate all groups and evaluate their mechanical result.

        Args:
            params: Runtime physical fields.
            state: Input configurations and velocities.
            argument: Positional frame, command or prescribed acceleration.
            target: Frame selection for kinematics.
            control: Empty command array for unactuated forward dynamics.
            tau: Global or model-specific applied loads.
            acceleration: Global or model-specific desired accelerations.
            out: Optional independent arrays matching the operation layout.
            workspace: Reusable scratch for this query.
            status: Optional sticky diagnostics in caller world order.

        Returns:
            Original destination and updated diagnostics.

        Raises:
            TypeError: If a supplied operand has an unexpected type.
            ValueError: If a shape, owner or address range is incompatible.
        """
        target, vector = mech.inputs(
            run, name, params, state, argument, target, control, tau, acceleration
        )
        if workspace is None:
            workspace = allocate_workspace(run, name, target=target)
        elif (
            workspace.runtime is not run
            or workspace.name != name
            or workspace.target != target
        ):
            raise ValueError("Workspace does not match the query")
        if out is None:
            out = allocate_output(run, name, target=target)
        outputs = {run.models[0]: out} if len(run.groups) == 1 else out
        if not isinstance(outputs, dict) or outputs.keys() != run.groups.keys():
            raise ValueError("Supply one output per model")
        occupied = [
            _storage(x) for d in (params, state) for x in d._leaves.values() if x.size
        ]
        if vector is not None:
            values = vector.values() if isinstance(vector, dict) else (vector,)
            occupied.extend(_storage(x) for x in values)
        for model, group in workspace.groups.items():
            dest = outputs[model]
            if isinstance(dest, DynamicsTerms) != isinstance(
                group.layout.shape, DynamicsTerms
            ):
                raise TypeError(f"Expected matching output container for {name}")
            for field, shape in zip(
                _arrays(dest), _arrays(group.layout.shape), strict=True
            ):
                run._ops.validate(run, field, "out")
                start, end = _storage(field)
                if field.shape != shape or any(
                    start < stop and begin < end for begin, stop in occupied
                ):
                    raise ValueError(
                        f"Expected independent out buffer with shape {shape}"
                    )
                occupied.append((start, end))
        if status is None:
            status = run.status()
        if (
            not isinstance(status, WarpStatus)
            or status.code.device != run.device
            or status.code.size != run.num_worlds
        ):
            raise ValueError("Incompatible status buffer")
        for model, group in workspace.groups.items():
            _launch(
                group, params, state, vector, outputs[model], operation, workspace.codes
            )
        status.record(workspace.codes, operation)
        return out, status

    return evaluate
