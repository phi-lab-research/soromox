"""Native GVS launch sequences for reusable forward workspaces."""

import warp as wp

from ..common.buffers import array, chain_workspace, named_workspace, workspace
from ..common.floating_kinematics import prepare_floating_kinematics
from ..config import gvs_block_dim
from . import (
    launch_homogeneous_cell_terms,
    launch_homogeneous_cooperative_joint_terms,
    launch_homogeneous_floating_persistent_chain,
    launch_homogeneous_gvs_forward_kinematics,
    launch_homogeneous_gvs_inertial_jacobians,
    launch_homogeneous_gvs_kinematics,
    launch_homogeneous_joint_terms,
    launch_homogeneous_persistent_chain,
    launch_parameterized_cell_terms,
    launch_parameterized_gvs_kinematics,
)
from .cell import CellProjection
from .operands import (
    GVSFloatingKinematicsOperands,
    GVSFloatingOperands,
    GVSFloatingPipelineShapes,
    GVSKinematicsOperands,
    GVSKinematicsShapes,
    GVSOperands,
    GVSPipelineShapes,
)
from .strain_parameterization import native_strain_data


@wp.kernel(enable_backward=False)
def _gather(
    joint_q: wp.array2d[wp.float64],
    joint_qd: wp.array2d[wp.float64],
    mapping: wp.array2d[wp.int32],
    q: wp.array2d[wp.float64],
    qd: wp.array2d[wp.float64],
):
    """Gather padded link coordinates and velocities together.

    Args:
        joint_q: Internal coordinates.
        joint_qd: Internal velocities.
        mapping: Link to active coordinate indices, negative for padding.
        q: Local coordinates.
        qd: Local velocities.

    Returns:
        None. Writes padded link arrays.
    """
    row, col = wp.tid()
    world = row // mapping.shape[0]
    index = mapping[row % mapping.shape[0], col]
    q[row, col] = joint_q[world, index] if index >= 0 else wp.float64(0.0)
    qd[row, col] = joint_qd[world, index] if index >= 0 else wp.float64(0.0)


@wp.kernel(enable_backward=False)
def _expand(
    local: wp.array2d[wp.float64],
    mapping: wp.array2d[wp.int32],
    active: wp.array2d[wp.float64],
):
    """Scatter local joint tangents into active velocity columns.

    Args:
        local: Padded joint tangent rows.
        mapping: Active to local joint columns.
        active: Dense active tangent rows.

    Returns:
        None. Writes all active columns.
    """
    row, col = wp.tid()
    index = mapping[(row // 6) % mapping.shape[0], col]
    active[row, col] = local[row, index] if index >= 0 else wp.float64(0.0)


def operands(model, device):
    """Choose fixed or augmented GVS dynamics operands.

    Args:
        model: GVS model.
        device: Target Warp device.

    Returns:
        Runtime model operands with a device-specific lane count.
    """
    cls = GVSFloatingOperands if model.floating_base else GVSOperands
    return cls.from_model(
        model, block_dim=gvs_block_dim(model.num_velocities, gpu=device.is_cuda)
    )


class _LocalTerms:
    """Shared joint and link geometry for one forward operation."""

    def __init__(self, op, batch_size, dofs, device):
        """Prepare local gathers, tangent expansion and cell launches.

        Args:
            op: Dynamics or relative kinematics operands.
            batch_size: Number of configurations.
            dofs: Number of internal coordinates.
            device: Target Warp device.

        Returns:
            None. Allocates all scratch arrays.
        """
        shapes = GVSPipelineShapes(
            batch_size, op.num_segments, dofs, op.max_dof, op.num_cells
        )
        self.q = wp.empty(shapes.local_state, dtype=wp.float64, device=device)
        self.qd = wp.empty_like(self.q)
        self.mapping = array(op.link_local_to_global, device)
        self.inverse = array(op.link_global_to_local, device)
        self.columns = array(op.joint_global_to_local, device)
        self.joint = (
            launch_homogeneous_cooperative_joint_terms
            if device.is_cuda
            else launch_homogeneous_joint_terms
        )
        joint = named_workspace(shapes.joint_outputs(), device)
        self.joint_inputs = {
            "basis": array(op.joint_basis.reshape(-1, op.max_dof), device),
            "reference": array(op.joint_reference, device),
            "local_to_global": array(op.joint_local_to_global, device),
        }
        self.joint_args = (*self.joint_inputs.values(), *joint.values())
        self.joint_outputs = joint.copy()
        self.local_tangent = joint["tangent_local"]
        self.active_tangent = wp.empty(
            (self.local_tangent.shape[0], dofs), dtype=wp.float64, device=device
        )
        self.count = array([op.num_cells], device)
        self.rows = array(op.link_basis_rows, device)
        self.geometry = (
            array(op.link_reference_z1.reshape(-1, 6), device),
            array(op.link_reference_z2.reshape(-1, 6), device),
            array(op.segment_lengths, device),
        )
        cell = named_workspace(shapes.cell_outputs(), device)
        self.cell_outputs = cell
        self.widths = array(op.cell_widths.reshape(-1), device)
        self.strain = None
        if op.strain_parameterization is None:
            self.cell = launch_homogeneous_cell_terms
            self.cell_inputs = {
                "basis_z1": array(
                    op.link_basis_z1_values.reshape(-1, op.max_dof), device
                ),
                "basis_z2": array(
                    op.link_basis_z2_values.reshape(-1, op.max_dof), device
                ),
                "basis_rows": self.rows,
                "reference_z1": self.geometry[0],
                "reference_z2": self.geometry[1],
                "segment_lengths": self.geometry[2],
                "cell_widths": self.widths,
                "num_cells": self.count,
                "order_zero": array([0], device),
            }
            self.cell_args = (*self.cell_inputs.values(), *cell.values())
        else:
            self.cell = launch_parameterized_cell_terms
            field = self.strain = native_strain_data(
                op.strain_parameterization, device=device
            )
            size = self.q.shape[0] * op.num_cells
            self.projection = (
                wp.empty(size, dtype=CellProjection, device=device)
                if device.is_cuda
                else None
            )
            self.derivatives = wp.empty(
                (size, field.kinds.shape[1], 6), dtype=wp.float64, device=device
            )
            self.cell_args = (
                field.kinds,
                field.coordinates,
                field.basis,
                field.weights,
                field.starts,
                field.angular_scaling,
                *self.geometry,
                self.widths,
                *cell.values(),
                self.projection,
                self.derivatives,
            )
        # The chain uses the expanded tangent. The joint kernel writes the
        # local tangent into the buffers already bound in joint_args.
        joint["tangent_local"] = self.active_tangent
        self.terms = (*joint.values(), *cell.values())
        self.joint_adjoint = joint["adjoint"]
        self.cell_adjoint = cell["adjoint"]
        self.cell_tangent = cell["tangent_local"]

    def launch(self, joint_q, joint_qd):
        """Evaluate local operators for the prepared chain or sampler.

        Args:
            joint_q: Internal coordinates.
            joint_qd: Internal velocities or zeros for kinematics.

        Returns:
            None. Updates the shared local arrays.
        """
        self.joint(joint_q, joint_qd, *self.joint_args)
        wp.launch(
            _expand,
            self.active_tangent.shape,
            inputs=[self.local_tangent, self.columns],
            outputs=[self.active_tangent],
        )
        wp.launch(
            _gather,
            self.q.shape,
            inputs=[joint_q, joint_qd, self.mapping],
            outputs=[self.q, self.qd],
        )
        self.cell(self.q, self.qd, *self.cell_args)


def dynamics(model, batch_size, device):
    """Prepare native fixed or floating chain dynamics.

    Args:
        model: GVS model.
        batch_size: Number of configurations.
        device: Target Warp device.

    Returns:
        Callable writing the three dynamics terms.
    """
    floating = model.floating_base
    op = operands(model, device)
    local = _LocalTerms(op, batch_size, model.num_internal_dofs, device)
    shapes = (
        GVSFloatingPipelineShapes if floating else GVSPipelineShapes
    ).from_operands(op, batch_size=batch_size)
    masses = op.weighted_inertias
    args = (
        local.inverse,
        array(op.active_dofs_per_segment, device),
        array(masses.reshape(-1, masses.shape[-1]), device),
        array(op.gravity_world if floating else op.gravity_base, device),
        *local.terms,
        local.count,
        array([op.block_dim], device),
        op.block_dim,
        *chain_workspace(shapes, device),
    )

    def launch(joint_q, joint_qd, outputs):
        """Assemble the requested batch of dynamics terms.

        Args:
            joint_q: Full configurations.
            joint_qd: Full velocities.
            outputs: Inertia, bias and gravity arrays.

        Returns:
            None. Writes all three arrays.
        """
        if floating:
            local.launch(joint_q[:, 7:], joint_qd[:, 6:])
            launch_homogeneous_floating_persistent_chain(
                joint_q[:, :7], joint_qd, *args, *outputs
            )
        else:
            local.launch(joint_q, joint_qd)
            launch_homogeneous_persistent_chain(joint_qd, *args, *outputs)

    return launch


def kinematics(model, batch_size, device, count, operation):
    """Prepare the selected world sample outputs.

    Args:
        model: GVS model.
        batch_size: Number of configurations.
        device: Target Warp device.
        count: Samples per rod.
        operation: Requested pose, Jacobian or combined output.

    Returns:
        Callable sampling directly from configurations.
    """
    floating = model.floating_base
    block = gvs_block_dim(model.num_velocities, gpu=device.is_cuda)
    op = (
        GVSFloatingKinematicsOperands if floating else GVSKinematicsOperands
    ).from_model(model, block_dim=block)
    if floating:
        op = op.relative
    local = _LocalTerms(op, batch_size, op.num_dofs, device)
    zero = wp.zeros((batch_size, op.num_dofs), dtype=wp.float64, device=device)
    shapes = GVSKinematicsShapes.from_operands(
        op, batch_size=batch_size, num_samples=count
    )
    args = (
        local.rows,
        *local.geometry,
        array(op.segment_starts, device),
        array(op.integration_points, device),
        array(op.basis_type_index, device),
        array(op.basis_active_params, device),
        array(op.basis_order_params, device),
        array(op.magnus_points, device),
        array([int(op.scale_rotational_basis_by_length)], device),
        array([op.global_eps, op.tangent_eps], device),
        local.count,
    )
    base = array(op.base_transform, device)
    before, after = (), ()
    field = local.strain
    if operation == "pose" and field is None:
        sample = launch_homogeneous_gvs_forward_kinematics
        args = (
            local.joint_adjoint,
            local.cell_adjoint,
            base,
            local.mapping,
            *args,
            *workspace(shapes.pose_workspace(), device),
        )
    else:
        args = (
            local.joint_adjoint,
            local.active_tangent,
            local.cell_adjoint,
            local.cell_tangent,
            base,
            local.mapping,
            local.inverse,
            *args,
            block,
        )
        if field is not None:
            sample = launch_parameterized_gvs_kinematics
            args += (
                field.angular_scaling,
                field.kinds,
                field.coordinates,
                field.basis,
                field.weights,
            )
            if operation == "pose":
                after = (
                    wp.empty(shapes.jacobian_output(), dtype=wp.float64, device=device),
                )
            elif operation == "jacobian" and not floating:
                before = (
                    wp.empty(shapes.pose_output(), dtype=wp.float64, device=device),
                )
        elif operation == "jacobian" and not floating:
            sample = launch_homogeneous_gvs_inertial_jacobians
        else:
            sample = launch_homogeneous_gvs_kinematics
        args += workspace(shapes.workspace(), device)

    def launch(joint_q, s, outputs):
        """Sample the internal chain in its mounting frame.

        Args:
            joint_q: Internal configurations.
            s: Physical distances.
            outputs: Requested sample arrays.

        Returns:
            None. Writes the supplied arrays.
        """
        local.launch(joint_q, zero)
        sample(joint_q, s, *args, *before, *outputs, *after)

    if floating:
        return prepare_floating_kinematics(
            launch, shapes, operation, False, block, device
        )
    return launch
