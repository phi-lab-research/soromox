"""Validate and launch mechanical queries in Warp model groups."""

from functools import partial
from math import prod
from threading import local
from typing import Any
from weakref import ref

import warp as wp

from .... import model as sm
from ... import mechanics as mech
from ...arrays import Parameters, State
from ...integration.fixed import FixedStepIntegrator
from ...mechanics import DynamicsTerms
from ...queries import Query
from ...runtime import ModelRuntime
from ...status import OPERATION_IDS
from .. import groups as batches
from ..scheduling import commands as submit
from ..scheduling import run_sequence
from ..scheduling.cpu.partitions import bind_world_ranges, join_world_ranges
from ..scheduling.cuda.streams import current_stream
from ..scheduling.queries import bind_query, can_reuse_commands, retain_for_capture
from ..status import WarpStatus
from . import kernels, recursive
from .cuda.queries import (
    launch_cuda_dense_dynamics,
    launch_cuda_dense_motion,
    launch_cuda_tree_dynamics,
    launch_cuda_tree_motion,
    launch_packed_dynamics,
    try_launch_batched_forward_dynamics,
)
from .dynamics_terms import evaluate_dynamics_term_kernel
from .kernels.cpu.assembly import export_terms_cpu_kernel
from .kernels.cpu.coordinate_impedance import forward_dynamics_with_impedance_cpu_kernel
from .kernels.cpu.motion import evaluate_projection_motion_cpu_kernel
from .kernels.cuda.assembly import export_terms_cuda_kernel
from .kernels.cuda.coordinate_impedance import (
    solve_impedance_directions_cuda_kernel,
    solve_impedance_efforts_cuda_kernel,
)
from .kernels.cuda.motion import pack_planar_inputs_cuda_kernel
from .kernels.operands import validate_float32_output_kernel
from .motion import motion_columns as allocated_columns
from .strain import evaluate_strain_kernel
from .workspace import (
    Workspace,
    _allocate_output,
    _MechanicsBuffers,
    _StrainBuffers,
    allocate_step_workspace,
    allocate_workspace,
    observe_solve,
    runtime_workspace,
)


def launch_pack_operands(
    group: _MechanicsBuffers, params: Parameters, state: State, generalized_input: Any
) -> None:
    """Refresh this model's packed fields in a single launch.

    Args:
        group: Mechanical workspace for this model.
        params: Current physical fields.
        state: Current state.
        generalized_input: Optional generalized effort or acceleration.

    Returns:
        None. Writes the current values into the group buffer.
    """
    model = group.layout.model
    num_worlds = len(group.layout.world_ids)
    device = group.packed_params.device
    q = state[model].q
    v = state[model].v
    is_grouped = isinstance(generalized_input, dict)
    operand = generalized_input[model] if is_grouped else generalized_input
    fields = submit.fields(group.bind_params, params)
    if not submit.is_preparing() and device.is_capturing:
        retain_for_capture(device, fields, params, group)
    if (
        group.cuda_dense_stages is not None
        and group.cuda_dense_stages.fuse_planar_motion_and_projection
    ):
        submit.launch(
            pack_planar_inputs_cuda_kernel,
            dim=num_worlds * 32,
            inputs=[
                group.world_ids,
                fields,
                q,
                v,
                group.config_start,
                group.motion_workspace,
                group.dynamics_workspace,
                group.dof_indices,
                group.cuda_dense_stages.valid,
            ],
            outputs=[group.packed_params, group.status_codes],
            device=device,
            block_dim=32,
        )
        return
    submit.launch(
        kernels.pack_operands_kernel,
        dim=(num_worlds, len(group.layout.fields) + 3),
        inputs=[
            group.world_ids,
            fields,
            q,
            v,
            v if operand is None else operand,
            operand is not None,
            not is_grouped,
            group.config_start,
            group.dof_indices,
            group.motion_workspace.strain_basis.components.shape[0],
        ],
        outputs=[group.packed_params],
        device=device,
    )


def launch_mechanics(
    group: _MechanicsBuffers | _StrainBuffers,
    params: Parameters,
    state: State,
    generalized_input: Any,
    operation_id: int,
    output: Any,
    global_status_codes: wp.array,
    *,
    assembled: bool = False,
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
        assembled: The mixed CUDA batch already computed this group’s output.

    Returns:
        None. Enqueue writes to output and global_status_codes on the current stream.
    """
    model = group.layout.model
    device = group.world_ids.device
    num_worlds = len(group.layout.world_ids)
    if isinstance(group, _StrainBuffers):
        submit.zero(group.status_codes)
        shape = (num_worlds, prod(output.shape[1:]))
        submit.launch(
            evaluate_strain_kernel,
            dim=shape,
            inputs=[
                group.basis,
                group.link.layout.q.start,
                group.link.layout.spatial_discretization.normalize_rotation,
                params._leaves[group.layout.fields[0]],
                params._leaves[group.layout.fields[1]],
                state[model].q,
            ],
            outputs=[output.reshape(shape), group.status_codes],
            device=device,
        )
    else:
        if not assembled:
            launch_pack_operands(group, params, state, generalized_input)
        if (
            group.cuda_dense_stages is not None
            and operation_id != OPERATION_IDS["forward_dynamics"]
        ):
            first, *forces = _arrays(output)
            primary = first.reshape((num_worlds, prod(first.shape[1:])))
            # Single component queries use only the primary slot.
            if not forces:
                forces = [primary] * 3
            _launch_packed(
                group, operation_id, None, params.runtime, assembled=assembled
            )
            submit.launch(
                export_terms_cuda_kernel,
                dim=num_worlds * 32,
                inputs=[
                    group.dynamics_workspace.terms,
                    group.cuda_dense_stages.sites.loads,
                    group.world_ids,
                    group.status_codes,
                ],
                outputs=[global_status_codes, primary, *forces],
                device=device,
                block_dim=32,
            )
            return
        _launch_packed(group, operation_id, output, params.runtime, assembled=assembled)
        if operation_id == OPERATION_IDS["forward_dynamics"] and group.result.size:
            observer = observe_solve.get()
            if observer is not None:
                observer(group)
    submit.launch(
        kernels.scatter_status_codes_kernel,
        dim=num_worlds,
        inputs=[group.world_ids, group.status_codes],
        outputs=[global_status_codes],
        device=device,
    )


def _launch_worlds(
    runtime: ModelRuntime,
    group: _MechanicsBuffers,
    key: int,
    kernel: Any,
    inputs: list[Any],
) -> None:
    """Run a mechanical kernel across the worlds in a group.

    Args:
        runtime: Owner of the CPU workers.
        group: Shared buffers and cached commands.
        key: Operation ID, negated for the coordinate impedance correction.
        kernel: Warp function with a leading world offset.
        inputs: Kernel arguments after the offset.

    Returns:
        None. Write the acceleration or other query result and status.
    """
    num_worlds = len(group.layout.world_ids)
    device = group.packed_params.device
    outputs = [group.result, group.status_codes]
    if runtime._cpu_pool is not None and num_worlds > 1 and device.runtime.tape is None:
        if key not in group.bound_commands:
            group.bound_commands[key] = submit.cpu_world_commands(
                runtime._cpu_pool,
                runtime.num_threads,
                num_worlds,
                kernel,
                inputs,
                outputs,
            )
        submit.execute(group.bound_commands[key])
    else:
        submit.launch(
            kernel,
            dim=num_worlds,
            inputs=[0, *inputs],
            outputs=outputs,
            device=device,
            block_dim=32,
        )


def launch_projection_motion(
    group: _MechanicsBuffers,
    params: Parameters,
    state: State,
    world_batch: submit.WorldBatch,
) -> None:
    """Evaluate one trial configuration for both closure rows and physical inertia.

    Args:
        group: Private projection binding for the rollout.
        params: Fixed physical fields.
        state: Current Newton iterate.
        world_batch: Ordered kernel launches shared with constraint assembly.

    Returns:
        None. Overwrite motion and diagnostics for this iterate.
    """
    launch_pack_operands(group, params, state, None)
    num_dofs = state.v.shape[1]
    offset = group.config_start + state.q.shape[1] - num_dofs
    if group.cuda_recursive_stages is not None:
        launch_cuda_tree_motion(group, offset, num_dofs)
    elif group.cuda_dense_stages is not None:
        launch_cuda_dense_motion(group, offset, num_dofs)
    else:
        world_batch.launch(
            evaluate_projection_motion_cpu_kernel,
            inputs=[
                group.motion_workspace,
                group.packed_params,
                offset,
                num_dofs,
                group.factors or recursive.SpatialRecursiveFactors(),
                group.status_codes,
            ],
        )


def factor_inertia(
    group: _MechanicsBuffers,
    params: Parameters,
    state: State,
    status: WarpStatus,
    world_batch: submit.WorldBatch | None = None,
    *,
    motion_ready: bool = False,
) -> None:
    """Factor a homogeneous group's physical inertia for projection or impulses.

    Args:
        group: Ordinary dynamics scratch on the active stream.
        params: Current physical inputs.
        state: Configuration at which to evaluate the inertia.
        status: Sticky per-world diagnostics in local order.
        world_batch: Optional ordered kernel launches for the same worlds.
        motion_ready: Consume the final Newton traversal in this projection binding.

    Returns:
        None. Leave the physical factors in the shared mechanics buffers.
    """
    operation = OPERATION_IDS["forward_dynamics"]
    if not motion_ready:
        group = submit.current_tables().projected_inertia or group.physical_inertia
        launch_pack_operands(group, params, state, None)
    if motion_ready and state.runtime.device.is_cuda:
        num_dofs = state.v.shape[1]
        offset = group.config_start + state.q.shape[1] - num_dofs
        if group.cuda_recursive_stages is not None:
            launch_cuda_tree_dynamics(group, offset, num_dofs)
        else:
            launch_cuda_dense_dynamics(group, offset, num_dofs)
    else:
        _launch_packed(group, operation, None, state.runtime, world_batch)
    if world_batch is None:
        status.record(group.status_codes, operation)
    else:
        world_batch.after_join.append(
            partial(status.record, group.status_codes, operation)
        )


def _launch_packed(
    group: _MechanicsBuffers,
    operation_id: int,
    output: Any,
    runtime: ModelRuntime,
    world_batch: submit.WorldBatch | None = None,
    *,
    assembled: bool = False,
) -> None:
    """Evaluate the selected operation using packed parameters and state.

    Args:
        group: Native workspace for a single homogeneous group.
        operation_id: Stable ID for this mechanical operation.
        output: Validated destination array or dynamics terms.
        runtime: Owner of the CPU worker pool.
        world_batch: Optional partition shared with the physical response.
        assembled: Reuse an output computed across multiple CUDA groups.

    Returns:
        None. Write directly to the destination or convert the assembly scratch.
    """
    model = group.layout.model
    device = group.packed_params.device
    num_worlds = len(group.layout.world_ids)
    num_dofs = model.num_generalized_velocities
    configuration_offset = (
        group.config_start + model.num_generalized_coordinates - num_dofs
    )
    if group.result is None:
        submit.launch(
            evaluate_dynamics_term_kernel,
            dim=num_worlds,
            inputs=[
                group.packed_params,
                configuration_offset,
                num_dofs,
                group.motion_workspace,
                group.dynamics_workspace,
                model.num_generalized_coordinates != num_dofs,
                operation_id,
            ],
            outputs=[
                output.reshape((num_worlds, prod(output.shape[1:]))),
                group.status_codes,
            ],
            device=device,
            block_dim=32,
        )
        return
    if not assembled and group.cuda_recursive_stages is not None:
        if device.runtime.tape is not None:
            launch_cuda_tree_motion(group, configuration_offset, num_dofs)
            launch_cuda_tree_dynamics(group, configuration_offset, num_dofs)
        else:
            if operation_id not in group.bound_commands:
                with submit.prepare(submit.FieldTables()) as calls:
                    launch_cuda_tree_motion(group, configuration_offset, num_dofs)
                    launch_cuda_tree_dynamics(group, configuration_offset, num_dofs)
                group.bound_commands[operation_id] = partial(run_sequence, calls)
            submit.execute(group.bound_commands[operation_id])
    elif not assembled and group.cuda_dense_stages is not None:
        if not group.cuda_dense_stages.fuse_planar_motion_and_projection:
            launch_cuda_dense_motion(group, configuration_offset, num_dofs)
        launch_cuda_dense_dynamics(
            group,
            configuration_offset,
            num_dofs,
            solve=operation_id == OPERATION_IDS["forward_dynamics"],
        )
    elif not assembled:
        if group.dynamics_workspace is None:
            kernel = kernels.evaluate_frames_kernel
            inputs = [
                group.motion_workspace,
                group.packed_params,
                configuration_offset,
                num_dofs,
                group.dof_indices,
                group.metric_grid_start,
                operation_id == OPERATION_IDS["jacobian"],
            ]
        else:
            kernel = (
                recursive.forward_dynamics_kernel
                if group.factors is not None
                else recursive.generalized_effort_kernel
                if group.dynamics_workspace.recursive
                else kernels.evaluate_mechanics_kernel
            )
            inputs = [
                group.packed_params,
                configuration_offset,
                num_dofs,
                group.motion_workspace,
                group.dynamics_workspace,
                group.factors if group.factors is not None else operation_id,
            ]
            if device.is_cpu and group.impedance_workspace is not None:
                kernel = forward_dynamics_with_impedance_cpu_kernel
                inputs.append(group.impedance_workspace)
        if world_batch is not None:
            world_batch.launch(
                kernel, inputs=inputs, outputs=[group.result, group.status_codes]
            )
        else:
            _launch_worlds(runtime, group, operation_id, kernel, inputs)
    if device.is_cuda and group.impedance_workspace is not None:
        impedance = group.impedance_workspace
        if impedance.direction_status_codes is not None:
            submit.launch(
                solve_impedance_directions_cuda_kernel,
                dim=impedance.direction_status_codes.shape,
                inputs=[
                    group.factors,
                    allocated_columns(group.motion_workspace),
                    group.status_codes,
                    impedance,
                ],
                device=device,
                block_dim=32,
            )
        _launch_worlds(
            runtime,
            group,
            -operation_id,
            solve_impedance_efforts_cuda_kernel,
            [
                group.impedance_workspace,
                group.factors,
                allocated_columns(group.motion_workspace),
                group.packed_params,
                configuration_offset,
                group.dynamics_workspace.dt,
            ],
        )
    if output is None:
        return
    _export_result(group, output)


def _export_result(group: _MechanicsBuffers, output: Any) -> None:
    """Validate and unpack one completed CPU or CUDA result.

    Args:
        group: Packed mechanics scratch.
        output: Caller destinations for this model.

    Returns:
        None. Writes in local world order.
    """
    device = group.world_ids.device
    num_worlds = len(group.layout.world_ids)
    destinations = _arrays(output)
    if destinations[0].dtype == wp.float32:
        submit.launch(
            validate_float32_output_kernel,
            dim=num_worlds,
            inputs=[group.result, group.status_codes],
            device=device,
        )
    if device.is_cpu and isinstance(output, DynamicsTerms):
        submit.launch(
            export_terms_cpu_kernel,
            dim=num_worlds,
            inputs=[group.result],
            outputs=[
                dest.reshape((num_worlds, prod(dest.shape[1:])))
                for dest in destinations
            ],
            device=device,
        )
        return
    output_offset = 0
    for dest in destinations:
        width = prod(dest.shape[1:])
        if not width:
            continue
        source = group.result[:, output_offset : output_offset + width]
        target = dest.reshape((num_worlds, width))
        if dest is group.result:
            continue
        if dest.dtype == wp.float64:
            submit.copy(target, source)
        else:
            submit.launch(
                kernels.cast_output_kernel,
                dim=source.shape,
                inputs=[source],
                outputs=[target],
                device=device,
            )
        output_offset += width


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
        array: Validated integer or floating point array.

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
    operation_id = OPERATION_IDS[name]
    reusable = name in (
        *mech.TERM_NAMES,
        "dynamics_terms",
        "forward_dynamics",
        "inverse_dynamics",
    )

    # Keep scratch private to the calling thread and stream. Only retain
    # the latest target, so varying frame grids cannot grow an unbounded cache.
    scratch = local()

    def try_replay_terms(
        params: Parameters,
        state: State,
        workspace: Workspace | None,
        out: Any,
        status: WarpStatus,
    ) -> bool:
        """Try to submit cached dynamics terms commands for the same buffers and stream.

        Args:
            params: Physical fields.
            state: Mechanical state.
            workspace: Optional caller scratch.
            out: Result buffers.
            status: Accumulated diagnostics.

        Returns:
            True after submission, or False to validate and evaluate the query normally.
        """
        previous = getattr(scratch, "terms", None)
        if (
            previous is None
            or observe_solve.get() is not None
            or not can_reuse_commands(runtime.device, out=out, status=status)
        ):
            return False
        (
            binding,
            source,
            requested,
            destination,
            diagnostics,
            keys,
            arrays,
            signature,
        ) = previous
        if (
            binding.params is not params
            or state is not source
            or out is not destination
            or workspace is not requested
            or status is not diagnostics
            or current_stream(runtime.device) != binding.stream
            or params.runtime is not runtime
            or state.runtime is not runtime
        ):
            return False
        runtime._check_live()
        if (tuple(params._leaves), tuple(state._leaves)) != keys:
            return False
        if isinstance(out, dict) and (
            out.keys() != runtime.groups.keys()
            or any(not isinstance(out[m], DynamicsTerms) for m in out)
        ):
            return False
        current = terms_storage(params, state, out, status)
        if current != arrays or submit.buffer_signature(current) != signature:
            return False
        binding.replay()
        return True

    def terms_storage(
        params: Parameters, state: State, out: Any, status: WarpStatus
    ) -> tuple:
        """Flatten storage in stable model order.

        Args:
            params: Parameter fields.
            state: State fields.
            out: Homogeneous or mixed mechanical result.
            status: Device status.

        Returns:
            Ordered input, output and diagnostic arrays.
        """
        results = (out[m] for m in runtime.groups) if isinstance(out, dict) else (out,)
        return (
            *params._leaves.values(),
            *state._leaves.values(),
            *(a for t in results for a in _arrays(t)),
            status.code,
            status.operation,
            status.field,
            status.step,
            status.time,
            status.world_id,
        )

    def evaluate(
        params: Parameters,
        state: State,
        *,
        target: sm.Frame | dict | None = None,
        generalized_input: wp.array | dict | None = None,
        implicit_integrator: FixedStepIntegrator | None = None,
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
            implicit_integrator: Bound method for implicit passive forces, otherwise None.
            workspace: Optional Warp scratch for this query.
            out: Optional independent arrays matching the operation layout.
            status: Optional sticky diagnostics in caller world order.

        Returns:
            Original destination and updated diagnostics.

        Raises:
            TypeError: If a supplied operand has an unexpected type.
            ValueError: If a shape, owner or address range is incompatible.
        """
        if (
            workspace is None
            and target is None
            and out is None
            and status is None
            and observe_solve.get() is None
            and not isinstance(generalized_input, wp.array)
            and implicit_integrator is None
            and batches.can_group(runtime)
        ):
            return batches.execute(runtime, name, params, state, generalized_input)
        requested = workspace
        if workspace is None:
            stream = current_stream(runtime.device)
            cache = (
                implicit_integrator._scratch
                if implicit_integrator is not None
                else scratch
            )
            workspace = getattr(cache, "mechanics_workspace", None)
            if (
                workspace is None
                or workspace.target != target
                or cache.mechanics_stream != stream
            ):
                if implicit_integrator is not None:
                    workspace = allocate_step_workspace(implicit_integrator)
                elif target is None:
                    workspace = runtime_workspace(runtime, name)
                else:
                    workspace = allocate_workspace(runtime, name, target=target)
                cache.mechanics_workspace = workspace
                cache.mechanics_stream = stream
        elif (
            workspace.runtime is not runtime
            or workspace._step
            != (ref(implicit_integrator) if implicit_integrator is not None else None)
            or workspace.name != name
            or workspace.target != target
        ):
            raise ValueError("Workspace does not match the query")
        reuse = (
            reusable
            and implicit_integrator is None
            and observe_solve.get() is None
            and can_reuse_commands(runtime.device, out=out, status=status)
        )
        if out is None:
            out = _allocate_output(
                runtime, (group.layout for group in workspace.groups.values())
            )
        outputs = {runtime.models[0]: out} if len(runtime.groups) == 1 else out
        if not isinstance(outputs, dict) or outputs.keys() != runtime.groups.keys():
            raise ValueError("Supply one output per model")
        occupied = [
            _storage(x) for d in (params, state) for x in d._leaves.values() if x.size
        ]
        values = ()
        if generalized_input is not None:
            values = (
                tuple(generalized_input[model] for model in runtime.groups)
                if isinstance(generalized_input, dict)
                else (generalized_input,)
            )
            occupied.extend(_storage(x) for x in values)
        destinations = []
        for model, group in workspace.groups.items():
            dest = outputs[model]
            if isinstance(dest, DynamicsTerms) != isinstance(
                group.layout.shape, DynamicsTerms
            ):
                raise TypeError(f"Expected matching output container for {name}")
            for field, shape in zip(
                _arrays(dest), _arrays(group.layout.shape), strict=True
            ):
                wide = (
                    name == "forward_dynamics"
                    and getattr(field, "dtype", None) == wp.float64
                )
                runtime._ops.validate(
                    runtime, field, "out", dtype=wp.float64 if wide else None
                )
                start, end = _storage(field)
                if field.shape != shape:
                    raise ValueError(
                        f"Expected independent out buffer with shape {shape}"
                    )
                if end > start:
                    destinations.append((start, end))
        if status is not None:
            if not isinstance(status, WarpStatus):
                raise ValueError("Incompatible status buffer")
            for key in ("world_id", "code", "operation", "field", "step", "time"):
                array = getattr(status, key)
                if (
                    not isinstance(array, wp.array)
                    or array.dtype != (wp.float64 if key == "time" else wp.int32)
                    or array.device != runtime.device
                    or array.shape != (runtime.num_worlds,)
                    or not array.is_contiguous
                ):
                    raise ValueError(f"Incompatible status buffer for {key}")
                destinations.append(_storage(array))
        # A running maximum handles overlapping read-only views as well.
        last_input = last_output = 0
        for start, end, writes in sorted(
            [(a, b, False) for a, b in occupied if b > a]
            + [(a, b, True) for a, b in destinations]
        ):
            if start < last_output or (writes and start < last_input):
                raise ValueError("Expected independent out buffers")
            if writes:
                last_output = end
            else:
                last_input = max(last_input, end)
        if status is None:
            status = runtime.status()
        if reuse:
            buffers = (
                *state._leaves.values(),
                *values,
                *(x for model in runtime.groups for x in _arrays(outputs[model])),
                status.code,
                status.operation,
                status.field,
                status.step,
                status.time,
            )
            scratch.binding = bind_query(
                getattr(scratch, "binding", None),
                workspace,
                params,
                buffers,
                lambda: launch(
                    workspace, params, state, generalized_input, outputs, status
                ),
            )
            if name == "dynamics_terms":
                arrays = terms_storage(params, state, out, status)
                scratch.terms = (
                    scratch.binding,
                    state,
                    requested,
                    out,
                    status,
                    (tuple(params._leaves), tuple(state._leaves)),
                    arrays,
                    submit.buffer_signature(arrays),
                )
            scratch.binding.replay()
        else:
            launch(workspace, params, state, generalized_input, outputs, status)
        return out, status

    def launch(
        workspace: Workspace,
        params: Parameters,
        state: State,
        generalized_input: wp.array | dict | None,
        outputs: dict,
        status: WarpStatus,
    ) -> None:
        """Submit all layouts after validating buffers and aliasing.

        Args:
            workspace: Stable native scratch.
            params: Physical fields.
            state: Current configuration and velocity.
            generalized_input: Requested acceleration or force.
            outputs: Validated destinations in model order.
            status: Sticky diagnostics in caller order.

        Returns:
            None. The launches update the selected outputs and diagnostics.
        """
        if (
            name == "dynamics_terms"
            and runtime._cpu_pool is not None
            and len(workspace.groups) > 1
            and runtime.device.runtime.tape is None
            and submit.is_preparing()
            and all(group.result is not None for group in workspace.groups.values())
        ):
            ranges = []
            for group in workspace.groups.values():
                launch_pack_operands(group, params, state, None)
                batch = submit.WorldBatch(runtime)
                _launch_packed(group, operation_id, None, runtime, batch)
                submit.retain(batch.kernels)
                ranges.extend(
                    bind_world_ranges(
                        runtime.num_threads,
                        len(group.layout.world_ids),
                        *batch.kernels[0],
                        following=batch.kernels[1:],
                    )
                )
            submit.execute(
                join_world_ranges(runtime._cpu_pool, runtime.num_threads, ranges)
            )
            for model, group in workspace.groups.items():
                _export_result(group, outputs[model])
                submit.launch(
                    kernels.scatter_status_codes_kernel,
                    dim=len(group.layout.world_ids),
                    inputs=[group.world_ids, group.status_codes],
                    outputs=[workspace.status_codes],
                    device=runtime.device,
                )
            status.record(workspace.status_codes, operation_id)
            return
        batch = workspace._cuda_batch
        if batch is not None:
            # Device descriptors reference allocations owned by the host batch.
            submit.retain(batch)
            if runtime.device.is_capturing:
                retain_for_capture(runtime.device, batch)
        if batch is not None:
            if (
                name == "dynamics_terms"
                and submit.is_preparing()
                and not runtime.device.is_capturing
                and runtime.device.runtime.tape is None
                and all(
                    group.cuda_dense_stages is not None
                    for group in workspace.groups.values()
                )
            ):
                launch_packed_dynamics(
                    workspace.groups,
                    params,
                    state,
                    None,
                    outputs,
                    workspace.status_codes,
                    batch.launches,
                )
                status.record(workspace.status_codes, operation_id)
                return
            if (
                name == "forward_dynamics"
                and observe_solve.get() is None
                and try_launch_batched_forward_dynamics(
                    workspace.groups,
                    params,
                    state,
                    generalized_input,
                    outputs,
                    workspace.status_codes,
                    batch.launches,
                )
            ):
                if not submit.current_tables().local_solve_codes:
                    status.record(workspace.status_codes, operation_id)
                return
            for group in workspace.groups.values():
                if isinstance(group, _MechanicsBuffers) and (
                    group.cuda_dense_stages is not None
                    or group.cuda_recursive_stages is not None
                ):
                    launch_pack_operands(group, params, state, generalized_input)
            for kernel, size, inputs in batch.launches:
                submit.launch(
                    kernel, dim=size, inputs=inputs, device=runtime.device, block_dim=32
                )
        for model, group in workspace.groups.items():
            launch_mechanics(
                group,
                params,
                state,
                generalized_input,
                operation_id,
                outputs[model],
                workspace.status_codes,
                assembled=batch is not None
                and isinstance(group, _MechanicsBuffers)
                and (
                    group.cuda_dense_stages is not None
                    or group.cuda_recursive_stages is not None
                ),
            )
        status.record(workspace.status_codes, operation_id)

    return mech.bind(
        runtime,
        name,
        evaluate,
        try_replay_terms=try_replay_terms if name == "dynamics_terms" else None,
    )
