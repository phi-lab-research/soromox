"""Validate and launch mechanical queries in Warp model groups."""

from math import prod
from typing import Any

import warp as wp

from .... import model as sm
from ... import mechanics as mech
from ...arrays import Parameters, State
from ...mechanics import DynamicsTerms
from ...queries import Query
from ...runtime import ModelRuntime
from ..status import WarpStatus
from . import kernels
from .workspace import Workspace, _Buffers, allocate_output, allocate_workspace


def launch_mechanics(
    group: _Buffers,
    params: Parameters,
    state: State,
    generalized_input: Any,
    operation_id: int,
    output: Any,
    global_status_codes: wp.array,
) -> None:
    """Refresh operands and evaluate a single homogeneous group.

    Args:
        group: Workspace for the current group.
        params: Physical fields on the runtime device.
        state: State for all worlds.
        generalized_input: Load or desired acceleration, global or keyed by model.
        operation_id: Mechanical operation ID.
        output: Validated group destination.
        global_status_codes: Diagnostic scratch in global world order.

    Returns:
        None. Enqueue writes to output and global_status_codes on the current stream.
    """
    model = group.layout.model
    device = group.packed_params.device
    num_dofs = model.num_generalized_velocities
    num_worlds = len(group.layout.world_ids)
    first = 0

    def put(value: wp.array, use_global_ids: bool = False) -> None:
        """Append a field to the workspace.

        Args:
            value: Native field with one shared row or one row per world.
            use_global_ids: Gather by global ID instead of local group index.

        Returns:
            None. Write the next columns and advance the offset.
        """
        nonlocal first
        width = prod(value.shape[1:])
        if width == 0:
            return
        wp.launch(
            kernels.pack_operands_kernel,
            dim=(num_worlds, width),
            inputs=[
                value.flatten(),
                width,
                first,
                value.shape[0] == 1,
                group.world_ids,
                use_global_ids,
            ],
            outputs=[group.packed_params],
            device=device,
        )
        first += width

    for key in group.layout.fields:
        put(params._leaves[key])
    offset = first
    put(state[model].q)
    put(state[model].v)
    if generalized_input is None:
        if num_dofs:
            group.packed_params[:, first:].zero_()
    elif isinstance(generalized_input, dict):
        put(generalized_input[model])
    else:
        put(generalized_input, True)
    if group.path is not None:
        wp.launch(
            kernels.evaluate_frames_kernel,
            dim=num_worlds,
            inputs=[
                group.path,
                group.packed_params,
                offset,
                num_dofs,
                operation_id == mech.OPERATIONS.index("jacobian") + 1,
            ],
            outputs=[group.result, group.status_codes],
            device=device,
        )
    else:
        wp.launch(
            kernels.evaluate_mechanics_kernel,
            dim=num_worlds,
            inputs=[
                group.packed_params,
                offset,
                num_dofs,
                group.strain_indices,
                group.second_joint_position,
                group.sites,
                group.joint_coupling,
                operation_id,
            ],
            outputs=[group.result, group.status_codes],
            device=device,
        )
    wp.launch(
        kernels.scatter_status_codes_kernel,
        dim=num_worlds,
        inputs=[group.world_ids, group.status_codes],
        outputs=[global_status_codes],
        device=device,
    )
    offset = 0
    for dest in _arrays(output):
        width = prod(dest.shape[1:])
        if not width:
            continue
        source = group.result[:, offset : offset + width]
        target = dest.reshape((num_worlds, width))
        if dest.dtype == wp.float64:
            wp.copy(target, source)
        else:
            wp.launch(
                kernels.cast_output_kernel,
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
    if not array.size:
        return (0, 0)
    return array.ptr, array.ptr + array.size * (8 if array.dtype == wp.float64 else 4)


def resolve(runtime: ModelRuntime, name: str) -> Query:
    """Bind a validated native operation.

    Args:
        runtime: Prepared runtime.
        name: Query name.

    Returns:
        Callable that refreshes the workspace and returns the original destination.
    """
    operation_id = mech.OPERATIONS.index(name) + 1

    def evaluate(
        params: Parameters,
        state: State,
        *,
        target: sm.Frame | dict | None = None,
        generalized_input: wp.array | dict | None = None,
        workspace: Workspace | None = None,
        out: Any = None,
        status: WarpStatus | None = None,
    ) -> tuple[Any, WarpStatus]:
        """Validate all groups and evaluate their mechanical result.

        Args:
            params: Runtime physical fields.
            state: Input configurations and velocities.
            target: Frame selection for kinematics.
            generalized_input: Validated external force or prescribed acceleration.
            workspace: Optional Warp scratch for this query.
            out: Optional independent arrays matching the operation layout.
            status: Optional sticky diagnostics in caller world order.

        Returns:
            Original destination and updated diagnostics.

        Raises:
            TypeError: If a supplied operand has an unexpected type.
            ValueError: If a shape, owner or address range is incompatible.
        """
        if workspace is None:
            workspace = allocate_workspace(runtime, name, target=target)
        elif (
            workspace.runtime is not runtime
            or workspace.name != name
            or workspace.target != target
        ):
            raise ValueError("Workspace does not match the query")
        if out is None:
            out = allocate_output(runtime, name, target=target)
        outputs = {runtime.models[0]: out} if len(runtime.groups) == 1 else out
        if not isinstance(outputs, dict) or outputs.keys() != runtime.groups.keys():
            raise ValueError("Supply one output per model")
        occupied = [
            _storage(x) for d in (params, state) for x in d._leaves.values() if x.size
        ]
        if generalized_input is not None:
            values = (
                generalized_input.values()
                if isinstance(generalized_input, dict)
                else (generalized_input,)
            )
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
                runtime._ops.validate(runtime, field, "out")
                start, end = _storage(field)
                if field.shape != shape or any(
                    start < stop and begin < end for begin, stop in occupied
                ):
                    raise ValueError(
                        f"Expected independent out buffer with shape {shape}"
                    )
                occupied.append((start, end))
        if status is None:
            status = runtime.status()
        if (
            not isinstance(status, WarpStatus)
            or status.code.device != runtime.device
            or status.code.size != runtime.num_worlds
        ):
            raise ValueError("Incompatible status buffer")
        for model, group in workspace.groups.items():
            launch_mechanics(
                group,
                params,
                state,
                generalized_input,
                operation_id,
                outputs[model],
                workspace.status_codes,
            )
        status.record(workspace.status_codes, operation_id)
        return out, status

    return mech.bind(runtime, name, evaluate)
