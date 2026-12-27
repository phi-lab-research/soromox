"""Device storage shared by cell assembly and inertial force derivatives."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import warp as wp

from ...common.buffers import array
from ..operands import PlanarCellOperands, SpatialCellOperands
from .planar import PlanarCellData, planar_cell_data
from .topology import active_nodes, coordinate_maps


class SpatialCellGeometry:
    """Bind spatial link and joint data for a dynamics or kinematics plan.

    Forward kernels index the internal state. Derivative kernels index the
    full state, so the floating offsets are applied only to their own maps.
    """

    def __init__(self, op, device):
        self.operands = op
        self.device = device
        segments, cells, width = op.num_segments, op.num_cells, op.max_dof
        items = segments * cells
        self.joint_local_to_global = array(op.joint_local_to_global, device)
        self.link_local_to_global = array(op.link_local_to_global, device)
        self.joint_global_to_local = array(op.joint_global_to_local, device)
        self.link_global_to_local = array(op.link_global_to_local, device)
        self.joint_basis = array(
            np.asarray(op.joint_basis).reshape(segments * 6, width), device
        )
        self.joint_reference = array(
            np.asarray(op.joint_reference).reshape(segments, 6), device
        )
        self.link_reference_z1 = array(
            np.asarray(op.link_reference_z1).reshape(items, 6), device
        )
        self.link_reference_z2 = array(
            np.asarray(op.link_reference_z2).reshape(items, 6), device
        )
        self.segment_lengths = array(op.segment_lengths, device)
        self.cell_widths = array(np.asarray(op.cell_widths).reshape(items), device)
        self.num_cells = array([cells], device)
        self.link_constant_strain = array(op.link_constant_strain, device)
        self.link_basis_rows = (
            None if op.link_basis_rows is None else array(op.link_basis_rows, device)
        )
        if getattr(op, "strain_parameterization", None) is not None:
            # Nonlinear fields bind their own native strain descriptors.
            return
        if self.link_basis_rows is None:
            shape = (segments, cells, width, 6)
            if any(
                np.shape(b) != shape
                for b in (op.link_basis_z1_values, op.link_basis_z2_values)
            ):
                raise ValueError(
                    f"Expected dense spatial basis samples with shape {shape}"
                )
            packed = (items * width, 6)
        else:
            packed = (items, width)
        self.link_basis_z1 = array(
            np.asarray(op.link_basis_z1_values).reshape(packed), device
        )
        self.link_basis_z2 = array(
            np.asarray(op.link_basis_z2_values).reshape(packed), device
        )


class SpatialCellData(SpatialCellGeometry):
    """Shared spatial dynamics arrays with lazily prepared derivative maps."""

    def __init__(self, op, device):
        super().__init__(op, device)
        masses = np.asarray(op.weighted_inertias)
        self.weighted_inertias = array(masses.reshape(-1, masses.shape[-1]), device)
        self.gravity = array(op.gravity, device)
        self.active_dofs = array(op.active_dofs_per_segment, device)
        self.block_dim = array([op.block_dim], device)

    @cached_property
    def derivative_maps(self):
        """Reuse fixed maps and add the quaternion and velocity offsets once."""
        op = self.operands
        joints, links = coordinate_maps(op, planar=False)
        points = self.weighted_inertias.shape[0] // op.num_segments
        chain = wp.array(active_nodes(op, points), dtype=wp.vec2i, device=self.device)
        if not op.floating:
            return (
                self.joint_local_to_global,
                self.joint_local_to_global,
                self.link_local_to_global,
                chain,
            )

        def shifted(indices, offset):
            return array(np.where(indices < 0, -1, indices + offset), self.device)

        return shifted(joints, 7), shifted(joints, 6), shifted(links, 6), chain


@dataclass(frozen=True, eq=False)
class GVSCellGrid:
    """One rod's topology and immutable device arrays for all batch sizes.

    The grid owns both the original operands and their device representation.
    Each forward or derivative operation allocates its own mutable workspace.
    """

    operands: PlanarCellOperands | SpatialCellOperands
    device: wp.Device | str
    data: PlanarCellData | SpatialCellData = field(init=False)

    def __post_init__(self):
        device = wp.get_device(self.device)
        prepare = planar_cell_data if self.is_planar else SpatialCellData
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "data", prepare(self.operands, device))

    @property
    def is_planar(self):
        """Select the local motion kernels for these operands."""
        return isinstance(self.operands, PlanarCellOperands)
