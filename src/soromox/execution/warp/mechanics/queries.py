"""Validate and launch mechanical queries in Warp model groups."""

from collections.abc import Callable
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
from .. import commands as submit
from .. import groups as batches
from ..status import WarpStatus
from . import kernels, recursive
from .coordinate_impedance import (
    forward_dynamics_with_impedance_cpu_kernel,
    solve_impedance_directions_cuda_kernel,
    solve_impedance_efforts_cuda_kernel,
)
from .dynamics_terms import evaluate_dynamics_term_kernel
from .kernels import tree as tree_kernels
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


def launch_cuda_increments(
    group: _MechanicsBuffers,
    configuration_offset: int,
    num_dofs: int,
    valid: wp.array,
    *,
    compute_bias: bool,
) -> None:
    """Evaluate independent increments for dynamics or a single frame path.

    Args:
        group: Reusable storage for the traversal.
        configuration_offset: Velocity-aligned offset in the packed inputs.
        num_dofs: Velocity width of this traversal after any column compaction.
        valid: One flag per increment and world.
        compute_bias: Include velocity and convective acceleration.

    Returns:
        None. Write local motion and validity before spatial composition.
    """
    submit.launch(
        kernels.evaluate_increments_cuda_kernel,
        dim=valid.shape,
        inputs=[
            group.packed_params,
            configuration_offset,
            num_dofs,
            group.motion_workspace,
            compute_bias,
            valid,
        ],
        device=group.packed_params.device,
        block_dim=32,
    )


def _launch_cuda_dense_motion(
    group: _MechanicsBuffers, configuration_offset: int, num_dofs: int
) -> None:
    """Compose dense poses and columns for CUDA dynamics or projection.

    Args:
        group: Bound descriptors, operands, stage storage and destinations.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.

    Returns:
        None. Enqueue a fixed number of commands independent of refinement.
    """
    dense_stages = group.cuda_dense_stages
    dynamics_workspace = group.dynamics_workspace
    assert dense_stages is not None and dynamics_workspace is not None
    device = group.packed_params.device
    num_worlds = len(group.layout.world_ids)
    operands = [group.packed_params, configuration_offset, num_dofs]
    motion = [*operands, group.motion_workspace]
    launch_cuda_increments(
        group,
        configuration_offset,
        num_dofs,
        dense_stages.valid,
        compute_bias=not dynamics_workspace.inertia_only,
    )
    submit.launch(
        kernels.compose_motion_cuda_kernel,
        dim=num_worlds,
        inputs=[*motion, dynamics_workspace, dense_stages.valid, group.status_codes],
        device=device,
        block_dim=32,
    )
    submit.launch(
        kernels.compose_motion_columns_cuda_kernel,
        dim=(num_worlds, num_dofs),
        inputs=[group.motion_workspace],
        device=device,
        block_dim=32,
    )


def _launch_cuda_dense_dynamics(
    group: _MechanicsBuffers, configuration_offset: int, num_dofs: int
) -> None:
    """Assemble and factor dense inertia from composed CUDA motion.

    Args:
        group: Bound descriptors, operands, stage storage and destinations.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.

    Returns:
        None. Enqueue a fixed number of commands independent of refinement.
    """
    dense_stages = group.cuda_dense_stages
    dynamics_workspace = group.dynamics_workspace
    assert dense_stages is not None and dynamics_workspace is not None
    device = group.packed_params.device
    num_worlds = len(group.layout.world_ids)
    operands = [group.packed_params, configuration_offset, num_dofs]
    motion = [*operands, group.motion_workspace]
    submit.launch(
        kernels.project_sites_cuda_kernel,
        dim=(dense_stages.sites.loads.shape[0], num_worlds),
        inputs=[*motion, dynamics_workspace, dense_stages.sites],
        device=device,
        block_dim=32,
    )
    submit.launch(
        kernels.assemble_terms_cuda_kernel,
        dim=(
            num_dofs**2
            if dynamics_workspace.inertia_only
            else dynamics_workspace.terms.shape[1],
            num_worlds,
        ),
        inputs=[num_dofs, dense_stages.sites, dynamics_workspace],
        device=device,
        block_dim=32,
    )
    submit.launch(
        kernels.solve_forward_dynamics_cuda_kernel,
        dim=num_worlds,
        inputs=[
            *operands,
            dynamics_workspace.terms,
            dynamics_workspace.inertia_only,
            dense_stages.sites.loads,
        ],
        outputs=[group.result, group.status_codes],
        device=device,
        block_dim=32,
    )


def _execute_cuda_tree(calls: list[Callable[[], None]]) -> None:
    """Replay a branch schedule on the current CUDA stream.

    Args:
        calls: Native commands bound to the same workspace.

    Returns:
        None. Submit the commands in dependency order.
    """
    for launch in calls:
        launch()


def _launch_cuda_tree_motion(
    group: _MechanicsBuffers, configuration_offset: int, num_dofs: int
) -> None:
    """Compose recursive poses and compact columns along CUDA branches.

    Args:
        group: One homogeneous group and its recursive workspace.
        configuration_offset: Velocity-aligned configuration start.
        num_dofs: Generalized velocity width.

    Returns:
        None. Initialize terms and write motion in parent order.
    """
    recursive_stages = group.cuda_recursive_stages
    assert recursive_stages is not None
    device = group.packed_params.device
    num_worlds = len(group.layout.world_ids)
    motion = [
        group.packed_params,
        configuration_offset,
        num_dofs,
        group.motion_workspace,
    ]
    launch_cuda_increments(
        group,
        configuration_offset,
        num_dofs,
        recursive_stages.valid,
        compute_bias=not group.dynamics_workspace.inertia_only,
    )
    submit.launch(
        tree_kernels.initialize_tree_cuda_kernel,
        dim=num_worlds,
        inputs=[
            *motion,
            group.dynamics_workspace,
            recursive_stages.valid,
            recursive_stages.fixed_sites,
            group.status_codes,
        ],
        device=device,
        block_dim=32,
    )
    for first_branch, count in recursive_stages.motion.levels:
        submit.launch(
            tree_kernels.compose_branches_cuda_kernel,
            dim=(count, num_worlds),
            inputs=[
                group.motion_workspace,
                group.factors,
                recursive_stages.prefixes,
                recursive_stages.motion.nodes,
                recursive_stages.motion.ranges,
                first_branch,
                not group.dynamics_workspace.inertia_only,
            ],
            device=device,
            block_dim=32,
        )


def _launch_cuda_tree_dynamics(
    group: _MechanicsBuffers, configuration_offset: int, num_dofs: int
) -> None:
    """Project sites and eliminate blocks from composed CUDA motion.

    Args:
        group: One homogeneous group and its recursive workspace.
        configuration_offset: Velocity-aligned configuration start.
        num_dofs: Generalized velocity width.

    Returns:
        None. Write accelerations, status and reusable factors.
    """
    recursive_stages = group.cuda_recursive_stages
    assert recursive_stages is not None
    device = group.packed_params.device
    num_worlds = len(group.layout.world_ids)
    motion = [
        group.packed_params,
        configuration_offset,
        num_dofs,
        group.motion_workspace,
    ]
    sites = recursive_stages.projected_sites
    if sites.ranges is not None:
        submit.launch(
            tree_kernels.project_block_sites_cuda_kernel,
            dim=(sites.ranges.shape[0], num_worlds),
            inputs=[*motion, group.dynamics_workspace, sites],
            device=device,
            block_dim=32,
        )
    config = recursive_stages.elimination
    eliminate = tree_kernels.ELIMINATION_KERNELS[config]
    launch_width = config.launch_width(num_worlds)
    for first_branch, count in reversed(recursive_stages.blocks.levels):
        submit.launch(
            eliminate,
            dim=(count, launch_width),
            inputs=[
                *motion,
                group.dynamics_workspace,
                group.factors,
                sites,
                recursive_stages.blocks.nodes,
                recursive_stages.blocks.ranges,
                first_branch,
                group.result,
                recursive_stages.block_status_codes,
            ],
            device=device,
            block_dim=config.block_dim,
        )
    # Root branches substitute immediately in the elimination kernel.
    for first_branch, count in recursive_stages.blocks.levels[1:]:
        if group.dynamics_workspace.inertia_only:
            break
        submit.launch(
            tree_kernels.recover_branches_cuda_kernel,
            dim=(count, num_worlds),
            inputs=[
                group.factors,
                group.motion_workspace,
                recursive_stages.blocks.nodes,
                recursive_stages.blocks.ranges,
                first_branch,
                group.result,
                recursive_stages.block_status_codes,
            ],
            device=device,
            block_dim=32,
        )
    submit.launch(
        tree_kernels.finish_tree_cuda_kernel,
        dim=num_worlds,
        inputs=[recursive_stages.block_status_codes, group.result, group.status_codes],
        device=device,
        block_dim=32,
    )


def launch_mechanics(
    group: _MechanicsBuffers | _StrainBuffers,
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
        launch_pack_operands(group, params, state, generalized_input)
        _launch_packed(group, operation_id, output, params.runtime)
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
        _launch_cuda_tree_motion(group, offset, num_dofs)
    elif group.cuda_dense_stages is not None:
        _launch_cuda_dense_motion(group, offset, num_dofs)
    else:
        world_batch.launch(
            recursive.evaluate_projection_motion_cpu_kernel,
            inputs=[
                group.motion_workspace,
                group.packed_params,
                offset,
                num_dofs,
                group.factors or recursive.RecursiveFactors(),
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
            _launch_cuda_tree_dynamics(group, offset, num_dofs)
        else:
            _launch_cuda_dense_dynamics(group, offset, num_dofs)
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
) -> None:
    """Evaluate the selected operation using packed parameters and state.

    Args:
        group: Native workspace for a single homogeneous group.
        operation_id: Stable ID for this mechanical operation.
        output: Validated destination array or dynamics terms.
        runtime: Owner of the CPU worker pool.
        world_batch: Optional partition shared with the physical response.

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
    if group.cuda_recursive_stages is not None:
        if device.runtime.tape is not None:
            _launch_cuda_tree_motion(group, configuration_offset, num_dofs)
            _launch_cuda_tree_dynamics(group, configuration_offset, num_dofs)
        else:
            if operation_id not in group.bound_commands:
                with submit.prepare(submit.FieldTables()) as calls:
                    _launch_cuda_tree_motion(group, configuration_offset, num_dofs)
                    _launch_cuda_tree_dynamics(group, configuration_offset, num_dofs)
                group.bound_commands[operation_id] = partial(_execute_cuda_tree, calls)
            submit.execute(group.bound_commands[operation_id])
    elif group.cuda_dense_stages is not None:
        _launch_cuda_dense_motion(group, configuration_offset, num_dofs)
        _launch_cuda_dense_dynamics(group, configuration_offset, num_dofs)
    else:
        if group.dynamics_workspace is None:
            kernel = kernels.evaluate_frames_kernel
            inputs = [
                group.motion_workspace,
                group.packed_params,
                configuration_offset,
                num_dofs,
                group.dof_indices,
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
                    group.motion_workspace.motion_columns,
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
                group.motion_workspace.motion_columns,
                group.packed_params,
                configuration_offset,
                group.dynamics_workspace.dt,
            ],
        )
    if output is None:
        return
    output_offset = 0
    for dest in _arrays(output):
        width = prod(dest.shape[1:])
        if not width:
            continue
        source = group.result[:, output_offset : output_offset + width]
        target = dest.reshape((num_worlds, width))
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
    operation_id = OPERATION_IDS[name]

    # Keep scratch private to the calling thread and stream. Only retain
    # the latest target, so varying frame grids cannot grow an unbounded cache.
    scratch = local()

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
        if workspace is None:
            stream = wp.get_stream(runtime.device) if runtime.device.is_cuda else None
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
                wide = (
                    name == "forward_dynamics"
                    and getattr(field, "dtype", None) == wp.float64
                )
                runtime._ops.validate(
                    runtime, field, "out", dtype=wp.float64 if wide else None
                )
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
