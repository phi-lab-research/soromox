"""Bind retained inputs and schedule heterogeneous native Warp GVS evaluations."""

import math

import numpy as np
import warp as wp

from soromox.execution.warp.common.joints import JointTermsData
from soromox.execution.warp.common.recorded import (
    RecordedLayout,
    RecordedSchedule,
    recorded_placeholder,
)
from soromox.execution.warp.gvs.cell import GVSCellTermsData
from soromox.execution.warp.gvs.strain_parameterization import native_strain_data

from .actuation import _KERNELS as _ACTUATION_KERNELS
from .actuation import _RecordedThreadlikeData
from .dense import DenseOutputs
from .dynamics import _CPU_KERNELS as _CPU_DYNAMICS_KERNELS
from .dynamics import _KERNELS as _DYNAMICS_KERNELS
from .dynamics import _NodeTerms, _RecordedDynamicsData


class DifferentiableGVSDynamics:
    """Evaluate one rod with Warp AD, retaining fresh intermediates per call.

    ``operands`` is a GVSOperands or GVSFloatingOperands instance. Model arrays
    are converted at construction only; evaluation and differentiation use
    Warp exclusively. Inputs have shapes (1, coordinates) and (1, velocities). Use
    DifferentiableGVSDynamicsBatch for heterogeneous packed evaluation.
    """

    def __init__(self, operands, *, device="cpu", floating=False):
        """Prepare immutable model arrays and a single-rod launch schedule.

        Construct outside the Tape. Model conversion may read host/JAX arrays;
        evaluation uses Warp only.

        Args:
            operands (GVSOperands | GVSFloatingOperands): GVSOperands or GVSFloatingOperands with canonical model arrays.
            device (str | wp.Device): Warp device or device alias for copied constants and recorded
                evaluation.
            floating (bool): Whether operands and input states include a spatial floating base.

        Returns:
            result (None): Copies model constants to the device and caches workspace shapes.
        """
        self.device = wp.get_device(device)
        self.operands = operands
        self.floating = floating
        self.segments = int(operands.num_segments)
        self.cells = int(operands.num_cells)
        self.internal = int(
            operands.num_internal_dofs if floating else operands.num_dofs
        )
        self.velocities = self.internal + (6 if floating else 0)
        self.local = int(operands.max_dof)
        self.arrays = {}
        names = {
            "joint_basis": (self.segments * 6, self.local),
            "joint_reference": (self.segments, 6),
            "joint_local_to_global": None,
            "joint_global_to_local": None,
            "link_local_to_global": None,
            "link_global_to_local": None,
            "link_basis_z1_values": (self.segments * self.cells, self.local),
            "link_basis_z2_values": (self.segments * self.cells, self.local),
            "link_basis_rows": None,
            "link_reference_z1": (self.segments * self.cells, 6),
            "link_reference_z2": (self.segments * self.cells, 6),
            "segment_lengths": None,
            "cell_widths": (self.segments * self.cells,),
        }
        for name, shape in names.items():
            value = np.asarray(getattr(operands, name))
            if shape is not None:
                value = value.reshape(shape)
            dtype = wp.int32 if value.dtype.kind in "iu" else wp.float64
            self.arrays[name] = wp.array(value, dtype=dtype, device=self.device)
        mass = np.asarray(operands.weighted_inertias)
        self.points = mass.shape[1]
        # Full spatial inertia requires both triangles for parameter gradients.
        n = self.velocities
        mass_entries = n * n if mass.shape[-1] == 36 else n * (n + 1) // 2
        self.projection_count = mass_entries + 2 * n
        self.masses = wp.array(
            mass.reshape((-1, mass.shape[-1])), dtype=wp.float64, device=self.device
        )
        self.arrays["weighted_masses"] = self.masses
        self.gravity = wp.array(
            np.asarray(operands.gravity_world if floating else operands.gravity_base),
            dtype=wp.float64,
            device=self.device,
        )

        self.strain = native_strain_data(
            operands.strain_parameterization, device=self.device, requires_grad=True
        )
        # On CPU one thread can reuse the fixed basis operators across all columns.
        self.cell_lanes = (
            1
            if self.device.is_cpu and operands.strain_parameterization is None
            else max(6, self.local)
        )
        self.cell_count = wp.array([self.cells], dtype=wp.int32, device=self.device)
        self.order_zero = wp.zeros(1, dtype=wp.int32, device=self.device)

        nodes, rows = (
            self.segments * (self.cells + 1) + 1,
            self.segments * self.cells * 6,
        )
        self.shapes = {
            "ql": (self.segments, self.local),
            "vl": (self.segments, self.local),
            "ja": (self.segments * 6, 6),
            "jad": (self.segments * 6, 6),
            "jt": (self.segments * 6, self.local),
            "jtd": (self.segments * 6, 1),
            "jv": (self.segments * 6, 1),
            "ca": (rows, 6),
            "ct": (rows, self.local),
            "cv": (rows, 1),
            "cs": (rows, 1),
            "cd": (rows, 1),
            "jac": (nodes, 6, self.velocities),
            "bias": (nodes, 6),
            "velocity": (nodes, 6),
            "gravity": (nodes, 6),
            "inertia": (1, self.velocities, self.velocities),
            "coriolis": (1, self.velocities),
            "gravity_force": (1, self.velocities),
            "weighted_jac": (self.masses.shape[0], 6, self.velocities),
            "bias_wrench": (self.masses.shape[0], 6),
            "gravity_wrench": (self.masses.shape[0], 6),
            "composite_wrenches": (nodes - 1, 6, self.velocities + 2),
        }
        if self.floating:
            self.shapes.update(qi=(1, self.internal), vi=(1, self.internal))
        self._batch = DifferentiableGVSDynamicsBatch([self])

    def evaluate(self, q, v, *, parameters=None):
        """Evaluate inertia, velocity bias and gravity with native Warp gradients.

        Set requires_grad on differentiable inputs and call inside a Warp Tape.
        Retained intermediate storage belongs to this evaluation; do not change its
        inputs before backward.

        Args:
            q (wp.array): FP64 configuration array (1, num_coordinates) on the evaluator device.
            v (wp.array): FP64 velocity array (1, num_velocities) on the evaluator device.
            parameters (PreparedGVSParameters | None): Prepared GVSDesignParameters operand bundle, or None for
                authored constants.

        Returns:
            result (tuple[wp.array, wp.array, wp.array]): Tuple (M, C @ v, g) of fresh FP64
                arrays with shapes (1, Nv, Nv), (1, Nv), (1, Nv), where Nv includes
                floating-base velocities.

        Raises:
            ValueError: If input shapes, precision or devices do not match the
                evaluator.
        """
        return self._batch.evaluate([q], [v], parameters=[parameters])[0]

    def _frame(self, q, v, operands, arena, outputs=None):
        """Build one prototype descriptor for a cached heterogeneous layout.

        Args:
            q (wp.array): Placeholder configuration with shape (1, Nq).
            v (wp.array): Placeholder velocity with shape (1, Nv).
            operands (dict[str, wp.array]): Fixed operands with replaceable physical arrays.
            arena (RecordedArena): Prototype storage for every retained intermediate.
            outputs: Optional preallocated dense output rows.

        Returns:
            result (_RecordedDynamicsData): Descriptor used to compile pointer bindings;
                numerical stages have not run.
        """
        a = operands
        buffers = {} if outputs is None else outputs
        for name, shape in self.shapes.items():
            if name not in buffers:
                buffers[name] = arena.empty(shape)
        data = _RecordedDynamicsData()
        data.q, data.v, data.floating, data.points = q, v, self.floating, self.points
        data.root_gravity, data.link_mapping = self.gravity, a["link_local_to_global"]
        data.masses = a["weighted_masses"]
        joint = JointTermsData()
        joint.q, joint.qd = (buffers["qi"], buffers["vi"]) if self.floating else (q, v)
        joint.basis, joint.reference = a["joint_basis"], a["joint_reference"]
        joint.local_to_global = a["joint_local_to_global"]
        joint.adjoint, joint.adjoint_dot, joint.tangent_local = (
            buffers["ja"],
            buffers["jad"],
            buffers["jt"],
        )
        joint.tangent_dot_qd, joint.joint_velocity = buffers["jtd"], buffers["jv"]
        cell = GVSCellTermsData()
        cell.strain = self.strain
        cell.q_link, cell.qd_link = buffers["ql"], buffers["vl"]
        for field, name in [
            ("basis_z1", "link_basis_z1_values"),
            ("basis_z2", "link_basis_z2_values"),
            ("basis_rows", "link_basis_rows"),
            ("reference_z1", "link_reference_z1"),
            ("reference_z2", "link_reference_z2"),
            ("segment_lengths", "segment_lengths"),
            ("cell_widths", "cell_widths"),
        ]:
            setattr(cell, field, a[name])
        cell.num_cells, cell.order_zero = self.cell_count, self.order_zero
        cell.adjoint, cell.tangent_local = buffers["ca"], buffers["ct"]
        cell.link_velocity, cell.step_velocity, cell.tangent_velocity_dot = (
            buffers["cv"],
            buffers["cs"],
            buffers["cd"],
        )
        data.joint, data.cell = joint, cell
        joint_nodes, cell_nodes = _NodeTerms(), _NodeTerms()
        for terms, local, mapping in (
            (joint_nodes, joint, a["joint_global_to_local"]),
            (cell_nodes, cell, a["link_global_to_local"]),
        ):
            terms.adjoint, terms.tangent, terms.mapping = (
                local.adjoint,
                local.tangent_local,
                mapping,
            )
            terms.adjoint_dot = joint.adjoint_dot
        joint_nodes.relative_velocity, joint_nodes.tangent_dot = (
            joint.joint_velocity,
            joint.tangent_dot_qd,
        )
        cell_nodes.relative_velocity, cell_nodes.tangent_dot = (
            cell.step_velocity,
            cell.tangent_velocity_dot,
        )
        data.joint_nodes, data.cell_nodes = joint_nodes, cell_nodes
        for name in (
            "jac",
            "bias",
            "velocity",
            "gravity",
            "inertia",
            "coriolis",
            "gravity_force",
            "weighted_jac",
            "bias_wrench",
            "gravity_wrench",
            "composite_wrenches",
        ):
            setattr(data, name, buffers[name])
        return data


class DifferentiableGVSDynamicsBatch:
    """Record heterogeneous rods together, with shared or independent physical parameters.

    Construct from single-model evaluators outside the Tape. Inputs and returned
    triples contain one native array view per rod by default; shapes and base types may differ.
    Every call owns one packed workspace, preserving all nodes until backward.
    """

    def __init__(self, evaluators, *, retain_kinematics=False, _dense=False):
        """Cache a packed schedule for heterogeneous dynamics evaluators.

        Args:
            evaluators (Sequence[DifferentiableGVSDynamics]): Nonempty sequence of single-rod evaluators on one Warp device;
                sizes and base types may differ.
            _dense: Internal homogeneous layout for WarpEvaluator.
            retain_kinematics (bool): Return node Jacobians and inverse adjoints
                for evaluating poses and Jacobians at material points.

        Returns:
            result (None): Stores evaluator order, per-stage work maps and total workspace size.

        Raises:
            ValueError: If evaluators is empty or devices differ.
        """
        self.evaluators = tuple(evaluators)
        if not self.evaluators:
            raise ValueError("Provide at least one dynamics evaluator")
        self.device = self.evaluators[0].device
        if any(e.device != self.device for e in self.evaluators):
            raise ValueError("All evaluators must use the same device")
        counts = [
            (
                e.internal if e.floating else 0,
                e.segments * e.local,
                e.segments,
                e.segments * e.cells * e.cell_lanes,
                1,
                e.velocities,
                1,
                e.masses.shape[0] * e.velocities,
                e.velocities + 2,
                e.projection_count,
            )
            for e in self.evaluators
        ]
        self.schedule = RecordedSchedule(
            _RecordedDynamicsData,
            _CPU_DYNAMICS_KERNELS if self.device.is_cpu else _DYNAMICS_KERNELS,
            counts,
            [e.shapes.values() for e in self.evaluators],
            device=self.device,
        )

        self.parameter_names = (
            "segment_lengths",
            "link_basis_z1_values",
            "link_basis_z2_values",
            "weighted_masses",
        )
        self.defaults = [
            tuple(e.arrays[name] for name in self.parameter_names)
            for e in self.evaluators
        ]
        arena = self.schedule.arena()
        inputs, frames = [], []
        outputs = ("inertia", "coriolis", "gravity_force")
        self._dense = None
        if _dense:
            self._dense = DenseOutputs(
                arena, self.evaluators[0].shapes, outputs, self.evaluators
            )
            outputs = ()
        for e, defaults in zip(self.evaluators, self.defaults, strict=True):
            q = wp.empty(
                (1, e.internal + (7 if e.floating else 0)),
                dtype=wp.float64,
                device=self.device,
            )
            v = wp.empty((1, e.velocities), dtype=wp.float64, device=self.device)
            physical = [recorded_placeholder(x) for x in defaults]
            inputs.extend((q, v, *physical))
            operands = {
                **e.arrays,
                **dict(zip(self.parameter_names, physical, strict=True)),
            }
            row = self._dense.rows[len(frames)] if _dense else None
            frames.append(e._frame(q, v, operands, arena, row))
        if _dense:
            self._dense.rows.clear()
        if retain_kinematics:
            outputs += ("jac", "joint.adjoint", "cell.adjoint")
        self.layout = RecordedLayout(frames, inputs, arena, outputs)

    def evaluate(self, q, v, *, parameters=None, output_references=False):
        """Evaluate heterogeneous rods in shared recorded launches.

        Args:
            q (Sequence[wp.array]): Sequence of one-row configuration arrays, in evaluator order.
            v (Sequence[wp.array]): Sequence of one-row velocity arrays, in evaluator order.
            parameters (Sequence[PreparedGVSParameters | None] | None): Sequence of prepared operand bundles or None entries; None
                for the sequence uses all authored operands.
            output_references (bool): Return buffer references for the next packed stage.
                The default returns Warp arrays.

        Returns:
            result (list[tuple[wp.array, wp.array, wp.array]]): List of (M, C @ v, g) tuples in
                evaluator order. Each tuple has that rod's velocity dimensions and owns
                views into this call's workspace. With retain_kinematics,
                each tuple additionally contains node body Jacobians, joint inverse
                adjoints, and cell inverse adjoints. With output_references, entries are
                bindings. Call array() to access a Warp array for inspection or seeding.

        Raises:
            ValueError: If sequence lengths or any rod's input shape, precision or
                device are invalid.
        """
        parameters = [None] * len(self.evaluators) if parameters is None else parameters
        inputs = []
        for qi, vi, p, defaults in zip(q, v, parameters, self.defaults, strict=True):
            physical = defaults if p is None else p.bindings(self.parameter_names)
            inputs.extend((qi, vi, *physical))
        if self._dense is not None:
            descriptors, terms, histories = self._dense.bind(self.layout, inputs)
            self.schedule.launch_descriptors(descriptors)
            return terms, histories
        descriptors, outputs = self.layout.bind(
            inputs, output_references=output_references
        )
        self.schedule.launch_descriptors(descriptors)
        return outputs


class DifferentiableGVSThreadlike:
    """Native Warp derivatives for built-in linear threadlike routing and direct effort.

    Construct from ``GVSThreadlikeOperands`` outside a Tape. Each evaluation
    retains its strain and quadrature contributions until the Tape is reset.
    """

    def __init__(self, operands, *, device="cpu", floating=False):
        """Prepare linear threadlike routing constants and retained buffer shapes.

        Construct outside the Tape; numerical evaluation and differentiation use
        Warp only.

        Args:
            operands (GVSThreadlikeOperands): GVSThreadlikeOperands for built-in linear routing and direct
                effort.
            device (str | wp.Device): Warp device or alias for constants and evaluation.
            floating (bool): Whether configurations start with seven floating-base coordinates.

        Returns:
            result (None): Copies model constants and caches a single-rod packed schedule.
        """
        self.device = wp.get_device(device)
        self.offset = 7 if floating else 0
        names = (
            "link_local_to_global",
            "link_global_to_local",
            "link_basis",
            "reference_strain",
            "physical_points",
            "integration_weights",
            "segment_lengths",
            "normalized_points",
        )
        routing_names = (
            "intercepts",
            "slopes",
            "start_segments",
            "end_segments",
            "coordinate_scales",
        )
        for source, fields in ((operands, names), (operands.routing, routing_names)):
            for name in fields:
                value = np.asarray(getattr(source, name))
                setattr(
                    self,
                    name,
                    wp.array(
                        value,
                        dtype=wp.int32 if value.dtype.kind in "iu" else wp.float64,
                        device=self.device,
                    ),
                )

        self.field = native_strain_data(
            operands.strain_parameterization, device=self.device, requires_grad=True
        )
        self.field.mapping = wp.array(
            np.asarray(operands.link_local_to_global) + self.offset,
            dtype=wp.int32,
            device=self.device,
        )
        self.field.global_coordinates = 1
        self.eps = wp.array([operands.global_eps], dtype=wp.float64, device=self.device)

        segments, points = self.physical_points.shape
        coordinates, paths = (
            self.link_global_to_local.shape[1],
            self.coordinate_scales.shape[0],
        )
        self.shapes = {
            "strain": (1, segments, points, 6),
            "parts": (segments * points, self.link_basis.shape[3], paths),
            "force": (1, coordinates),
        }
        self._batch = DifferentiableGVSThreadlikeBatch([self])

    def evaluate(self, q, u, *, parameters=None):
        """Evaluate threadlike generalized force with native Warp gradients.

        Record on a Warp Tape and keep inputs unchanged until backward. The
        evaluation retains its strain and quadrature contributions.

        Args:
            q (wp.array): FP64 configuration array (1, num_coordinates) on the evaluator device.
            u (wp.array): FP64 direct-effort commands (1, num_actuators), in model actuator order.
            parameters (PreparedGVSParameters | None): Prepared GVSDesignParameters bundle supplying current bases,
                physical points and weights, or None for authored operands.

        Returns:
            result (wp.array): Fresh FP64 array (1, num_internal_dofs); floating-base force
                entries are omitted.

        Raises:
            ValueError: If input shapes, precision or devices differ from the evaluator
                contract.
        """
        return self._batch.evaluate([q], [u], parameters=[parameters])[0]

    def _frame(self, q, u, physical, arena):
        """Build prototype actuation bindings for a cached heterogeneous layout.

        Args:
            q (wp.array): Placeholder one-row configuration.
            u (wp.array): Placeholder one-row actuation commands.
            physical (tuple[wp.array, ...]): Placeholder basis, physical points and integration weights.
            arena (RecordedArena): Prototype storage for strain, contributions and force.

        Returns:
            result (_RecordedThreadlikeData): Prototype descriptor; no numerical stage runs.
        """
        data = _RecordedThreadlikeData()
        data.q, data.u, data.offset = q, u, self.offset
        data.basis, data.physical, data.weights, data.lengths = physical
        data.field, data.points = self.field, self.normalized_points
        data.local_mapping, data.global_mapping = (
            self.link_local_to_global,
            self.link_global_to_local,
        )
        data.reference, data.intercepts, data.slopes = (
            self.reference_strain,
            self.intercepts,
            self.slopes,
        )
        data.starts, data.ends, data.scales, data.eps = (
            self.start_segments,
            self.end_segments,
            self.coordinate_scales,
            self.eps,
        )
        for name, shape in self.shapes.items():
            setattr(data, name, arena.empty(shape))
        return data


class DifferentiableGVSThreadlikeBatch:
    """Record heterogeneous routing, coordinate counts, and physical parameters together."""

    def __init__(self, evaluators):
        """Cache a packed actuation schedule across heterogeneous rods.

        Args:
            evaluators (Sequence[DifferentiableGVSThreadlike]): Nonempty sequence of threadlike evaluators on one device;
                routing and coordinate counts may differ.

        Returns:
            result (None): Stores ordered evaluators, work maps and total workspace size.

        Raises:
            ValueError: If the sequence is empty or evaluator devices differ.
        """
        self.evaluators = tuple(evaluators)
        if not self.evaluators:
            raise ValueError("Provide at least one threadlike evaluator")
        self.device = self.evaluators[0].device
        if any(e.device != self.device for e in self.evaluators):
            raise ValueError("All evaluators must use the same device")
        counts = [
            tuple(math.prod(shape) for shape in e.shapes.values())
            for e in self.evaluators
        ]
        self.schedule = RecordedSchedule(
            _RecordedThreadlikeData,
            _ACTUATION_KERNELS,
            counts,
            [e.shapes.values() for e in self.evaluators],
            device=self.device,
        )

        self.parameter_names = (
            "link_basis",
            "physical_points",
            "integration_weights",
            "segment_lengths",
        )
        self.defaults = [
            tuple(getattr(e, name) for name in self.parameter_names)
            for e in self.evaluators
        ]
        arena = self.schedule.arena()
        inputs, frames = [], []
        for e, defaults in zip(self.evaluators, self.defaults, strict=True):
            q = wp.empty(
                (1, e.offset + e.link_global_to_local.shape[1]),
                dtype=wp.float64,
                device=self.device,
            )
            u = wp.empty(
                (1, e.coordinate_scales.shape[0]), dtype=wp.float64, device=self.device
            )
            physical = [recorded_placeholder(value) for value in defaults]
            inputs.extend((q, u, *physical))
            frames.append(e._frame(q, u, physical, arena))
        self.layout = RecordedLayout(frames, inputs, arena, ("force",))

    def evaluate(self, q, u, *, parameters=None):
        """Evaluate heterogeneous threadlike forces in shared recorded launches.

        Args:
            q (Sequence[wp.array]): One-row configuration arrays in evaluator order.
            u (Sequence[wp.array]): One-row command arrays in evaluator order.
            parameters (Sequence[PreparedGVSParameters | None] | None): Prepared per-rod bundles or None entries; None for the
                sequence uses authored operands.

        Returns:
            result (list[wp.array]): List of FP64 internal-force arrays, each shaped (1, that
                rod's internal DOFs), in evaluator order.

        Raises:
            ValueError: If sequence lengths or input array contracts do not match
                evaluators.
        """
        parameters = [None] * len(self.evaluators) if parameters is None else parameters
        inputs = []
        for qi, ui, p, defaults in zip(q, u, parameters, self.defaults, strict=True):
            physical = defaults if p is None else p.bindings(self.parameter_names)
            inputs.extend((qi, ui, *physical))
        descriptors, outputs = self.layout.bind(inputs)
        self.schedule.launch_descriptors(descriptors)
        return [row[0] for row in outputs]
