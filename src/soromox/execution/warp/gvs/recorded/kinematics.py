"""Evaluate material point kinematics from the node states saved by GVS dynamics."""

import math

import numpy as np
import warp as wp

from ...common.buffers import material_points
from ...common.floating_kinematics import (
    _compose_spatial_jacobians_at,
    _compose_spatial_poses_at,
)
from ...common.recorded import (
    RecordedArena,
    RecordedLayout,
    RecordedWork,
    make_recorded_kernel,
    recorded_placeholder,
)
from ..kinematics import (
    SPATIAL_DIM,
    GVSSamplesData,
    _gvs_samples_at,
    _load_node_pose,
    _relative_pose_from_inverse_adjoint,
    _store_node_pose,
    material_sample_at,
    segment_start_at,
)
from ..operands import GVSFloatingKinematicsOperands, GVSKinematicsOperands
from ..strain_parameterization import sample_strain_data

__all__ = ["DifferentiableGVSKinematics", "DifferentiableGVSKinematicsBatch"]


class _RecordedKinematics:
    """Bind material samples to the spatial nodes retained by a dynamics recording."""

    def __init__(
        self,
        samples,
        dynamics,
        *,
        base_transform,
        integration_points,
        basis_type_index,
        basis_active_params,
        basis_order_params,
        magnus_points,
        scale_rotational_basis_by_length,
        global_eps,
        tangent_eps,
    ):
        self.dynamics = dynamics
        self.device = dynamics.device
        self.floating_base = dynamics.floating
        lengths = np.asarray(dynamics.operands.segment_lengths)
        starts = np.concatenate(([0.0], np.cumsum(lengths)))
        samples = material_points(samples, starts[-1])
        segments = np.clip(
            np.searchsorted(starts, samples, side="left") - 1, 0, len(lengths) - 1
        )
        self.sample_segments = wp.array(segments, dtype=wp.int32, device=self.device)
        self.sample_fractions = wp.array(
            (samples - starts[segments]) / lengths[segments],
            dtype=wp.float64,
            device=self.device,
        )
        self.num_samples = len(samples)
        self.constants = dict(dynamics.arrays)
        self.sample_strain = sample_strain_data(
            dynamics.strain, self.constants["link_local_to_global"]
        )
        for name, values in (
            ("base_transform", base_transform),
            ("integration_points", integration_points),
            ("basis_active_params", basis_active_params),
            ("basis_order_params", basis_order_params),
            ("magnus_points", magnus_points),
        ):
            self.constants[name] = wp.array(
                np.asarray(values), dtype=wp.float64, device=self.device
            )
        self.constants["basis_type_index"] = wp.array(
            np.asarray(basis_type_index), dtype=wp.int32, device=self.device
        )
        for name, values, dtype in (
            (
                "scale_rotations_array",
                [int(scale_rotational_basis_by_length)],
                wp.int32,
            ),
            (
                "epsilons",
                [float(global_eps), float(tangent_eps)],
                wp.float64,
            ),
        ):
            self.constants[name] = wp.array(values, dtype=dtype, device=self.device)


class DifferentiableGVSKinematics(_RecordedKinematics):
    """Evaluate material samples from an existing recorded dynamics history.

    Each sample stays at a fixed fraction of its segment as the length changes.
    """

    def __init__(self, model, samples, dynamics):
        """Prepare fixed sample topology and immutable kinematic operands.

        Args:
            model: Canonical GVS model used by the recorded dynamics evaluator.
            samples: Nonempty physical sample coordinates in the original model [m].
            dynamics: DifferentiableGVSDynamics supplying native strain operands.

        Returns:
            None. Copies immutable operands to the evaluator device.
        """
        operands = (
            GVSFloatingKinematicsOperands.from_model(model, block_dim=1).relative
            if model.floating_base
            else GVSKinematicsOperands.from_model(model, block_dim=1)
        )
        super().__init__(
            samples,
            dynamics,
            base_transform=operands.base_transform,
            integration_points=operands.integration_points,
            basis_type_index=operands.basis_type_index,
            basis_active_params=operands.basis_active_params,
            basis_order_params=operands.basis_order_params,
            magnus_points=operands.magnus_points,
            scale_rotational_basis_by_length=operands.scale_rotational_basis_by_length,
            global_eps=operands.global_eps,
            tangent_eps=operands.tangent_eps,
        )

    def evaluate(self, q, history, *, parameters=None):
        """Compute sample poses and Jacobians from the dynamics outputs.

        Args:
            q: Generalized configuration (1,Nq).
            history: Three arrays: node body Jacobians, joint inverse adjoints,
                and cell inverse adjoints from retain_kinematics=True.
            parameters: Prepared physical design parameters, or None for authored lengths.

        Returns:
            Pair (poses, jacobians) shaped (1,S,4,4) and (1,S,6,Nv).
        """
        if not hasattr(self, "_batch"):
            self._batch = DifferentiableGVSKinematicsBatch([self])
        return self._batch.evaluate([q], [history], parameters=[parameters])[0]


@wp.func
def _advance_node_pose(
    node_pose: wp.array2d[wp.float64],
    node_item: int,
    adjoint: wp.array2d[wp.float64],
    base_row: int,
):
    """Write the next pose and keep its parent available for the backward pass.

    Args:
        node_pose: Stacked homogeneous transforms, including the root pose.
        node_item: Destination node immediately after its parent.
        adjoint: Stacked inverse motion adjoints for joints or cells.
        base_row: First row of the relative transform in the adjoint array.

    Returns:
        None. Stores the child transform in its own four rows.
    """
    parent = _load_node_pose(node_pose, node_item - 1)
    relative = _relative_pose_from_inverse_adjoint(adjoint, base_row)
    _store_node_pose(node_pose, node_item, parent * relative)


@wp.struct
class _KinematicsData:
    """Inputs, workspace and outputs for one rod in a packed evaluation.

    Attributes:
        q: Full generalized configuration (1, Nq).
        floating_base: Whether q includes a floating base.
        base_transform: Fixed base transform (4, 4).
        joint_adjoint: Inverse adjoints at joints from the dynamics evaluation.
        cell_adjoint: Inverse adjoints at integration cells.
        node_jacobian: Body Jacobians including the root (nodes, 6, Nv).
        sample_segments: Segment index of each material sample.
        sample_fractions: Normalized position of each sample in its segment.
        node_pose: Node transforms including the root (nodes * 4, 4).
        samples: Internal coordinates, node views and relative sample outputs.
        world_poses: World poses (1, S, 4, 4).
        world_jacobians: Inertial Jacobians (1, S, 6, Nv).
    """

    q: wp.array2d[wp.float64]
    floating_base: bool
    base_transform: wp.array2d[wp.float64]
    joint_adjoint: wp.array2d[wp.float64]
    cell_adjoint: wp.array2d[wp.float64]
    node_jacobian: wp.array3d[wp.float64]
    sample_segments: wp.array[wp.int32]
    sample_fractions: wp.array[wp.float64]
    node_pose: wp.array2d[wp.float64]
    samples: GVSSamplesData
    world_poses: wp.array4d[wp.float64]
    world_jacobians: wp.array4d[wp.float64]


@wp.func
def _prepare_kinematics(frame: _KinematicsData, index: int):
    """Compute internal coordinates, segment boundaries and node poses once per rod.

    Args:
        frame: Inputs and retained intermediate arrays for one rod.
        index: Unused work index for the single preparation task per rod.

    Returns:
        None. Fills the internal coordinate, segment start and pose arrays.
    """
    data = frame.samples
    offset = 7 if frame.floating_base else 0
    for i in range(data.q_internal.shape[1]):
        data.q_internal[0, i] = frame.q[0, offset + i]
    for i in range(data.segment_starts.shape[0]):
        data.segment_starts[i] = segment_start_at(data.segment_lengths, i)

    # Backward reads the parent transform at each joint and cell.
    num_cells = data.num_cells_array[0]
    _store_node_pose(frame.node_pose, 0, _load_node_pose(frame.base_transform, 0))
    for node_item in range(1, frame.node_pose.shape[0] // 4):
        segment = (node_item - 1) // (num_cells + 1)
        local = (node_item - 1) % (num_cells + 1)
        if local == 0:
            _advance_node_pose(
                frame.node_pose, node_item, frame.joint_adjoint, segment * SPATIAL_DIM
            )
        else:
            cell = segment * num_cells + local - 1
            _advance_node_pose(
                frame.node_pose, node_item, frame.cell_adjoint, cell * SPATIAL_DIM
            )


@wp.func
def _copy_kinematics_jacobian(frame: _KinematicsData, index: int):
    """Copy one internal Jacobian entry, skipping the root and base velocities.

    Args:
        frame: Inputs and retained intermediate arrays for one rod.
        index: Flattened row and column in the internal Jacobian.

    Returns:
        None. Writes one entry in the sample evaluator's internal Jacobian.
    """
    node_jacobian = frame.samples.node_jacobian
    num_dofs = node_jacobian.shape[1]
    row, column = index // num_dofs, index % num_dofs
    num_base_velocities = SPATIAL_DIM if frame.floating_base else 0
    node_jacobian[row, column] = frame.node_jacobian[
        1 + row // SPATIAL_DIM, row % SPATIAL_DIM, num_base_velocities + column
    ]


@wp.func
def _sample_kinematics(frame: _KinematicsData, sample: int):
    """Evaluate a material sample and express its pose and Jacobian in the world frame.

    Args:
        frame: Inputs and retained intermediate arrays for one rod.
        sample: Index into the rod's material sample coordinates.

    Returns:
        None. Stores the sample pose and inertial Jacobian in world coordinates.
    """
    data = frame.samples
    data.s[0, sample] = material_sample_at(
        data.segment_lengths,
        data.segment_starts,
        frame.sample_segments[sample],
        frame.sample_fractions[sample],
    )
    _gvs_samples_at(data, 0, sample)
    if frame.floating_base:
        _compose_spatial_poses_at(0, sample, frame.q, data.poses, frame.world_poses)
        _compose_spatial_jacobians_at(
            0, sample, frame.q, data.poses, data.jacobians, frame.world_jacobians
        )


_PREPARE = make_recorded_kernel(_prepare_kinematics, _KinematicsData)
_COPY_JACOBIAN = make_recorded_kernel(_copy_kinematics_jacobian, _KinematicsData)
_SAMPLES = make_recorded_kernel(_sample_kinematics, _KinematicsData)


class DifferentiableGVSKinematicsBatch:
    """Compute poses and Jacobians for rods with different models and sample counts.

    Each call shares three kernel launches across the batch and allocates a fresh
    workspace for the backward pass.
    """

    _dense = False

    def __init__(self, evaluators):
        """Cache workspace shapes and compact per-stage work maps.

        Args:
            evaluators: Nonempty ordered DifferentiableGVSKinematics instances on one device.

        Returns:
            None. Prepares immutable shapes and defers pointer-layout compilation until use.

        Raises:
            ValueError: If the sequence is empty or devices differ.
        """
        self.evaluators = tuple(evaluators)
        if not self.evaluators:
            raise ValueError("Provide at least one kinematics evaluator")
        self.device = self.evaluators[0].device
        if any(evaluator.device != self.device for evaluator in self.evaluators):
            raise ValueError("All evaluators must use the same device")
        self.shapes = []
        for evaluator in self.evaluators:
            dynamics = evaluator.dynamics
            nodes = dynamics.shapes["jac"][0]
            shapes = {
                "q_internal": (1, dynamics.internal),
                "segment_starts": (dynamics.segments + 1,),
                "s": (1, evaluator.num_samples),
                "node_pose": (nodes * 4, 4),
                "node_jacobian": ((nodes - 1) * 6, dynamics.internal),
                "relative_poses": (1, evaluator.num_samples, 4, 4),
                "relative_jacobians": (1, evaluator.num_samples, 6, dynamics.internal),
            }
            if evaluator.floating_base:
                shapes.update(
                    world_poses=(1, evaluator.num_samples, 4, 4),
                    world_jacobians=(1, evaluator.num_samples, 6, dynamics.velocities),
                )
            self.shapes.append(shapes)
        self.size = sum(
            math.prod(shape) for shapes in self.shapes for shape in shapes.values()
        )
        self.prepare = RecordedWork([1] * len(self.evaluators), device=self.device)
        self.jacobian = RecordedWork(
            [math.prod(s["node_jacobian"]) for s in self.shapes], device=self.device
        )
        self.samples = RecordedWork(
            [evaluator.num_samples for evaluator in self.evaluators], device=self.device
        )
        self.layout = None

    def _compile(self, inputs):
        """Compile nested descriptor bindings once for the heterogeneous input shapes.

        Args:
            inputs: Configuration, node Jacobians, joint and cell adjoints, and segment lengths per rod.

        Returns:
            RecordedLayout exposing final poses and inertial Jacobians per rod.
        """
        placeholders = [recorded_placeholder(a) for a in inputs]
        for i, evaluator in enumerate(self.evaluators):
            dynamics = evaluator.dynamics
            expected = (
                (1, dynamics.internal + (7 if evaluator.floating_base else 0)),
                dynamics.shapes["jac"],
                dynamics.shapes["ja"],
                dynamics.shapes["ca"],
                (dynamics.segments,),
            )
            for value, shape in zip(
                placeholders[5 * i : 5 * i + 5], expected, strict=True
            ):
                if (
                    value.shape != shape
                    or value.dtype != wp.float64
                    or value.device != self.device
                ):
                    raise ValueError(
                        "Kinematics inputs must match each rod's FP64 shapes and device"
                    )
        arena = RecordedArena(self.size, device=self.device)
        frames = []
        outputs = ("world_poses", "world_jacobians")
        dense_fields = ()
        if self._dense:
            # Fixed bases write directly to the relative sample buffers.
            dense_fields = (
                outputs
                if self.evaluators[0].floating_base
                else ("relative_poses", "relative_jacobians")
            )
            outputs = ()
        rows, self._output_views = arena.allocate_rows(
            self.shapes, dense_fields=dense_fields
        )
        for i, (evaluator, shapes, buffers) in enumerate(
            zip(self.evaluators, self.shapes, rows, strict=True)
        ):
            frame = _KinematicsData()
            (
                frame.q,
                frame.node_jacobian,
                frame.joint_adjoint,
                frame.cell_adjoint,
                lengths,
            ) = placeholders[5 * i : 5 * i + 5]
            data = GVSSamplesData()
            data.strain = evaluator.sample_strain
            for name in GVSSamplesData.vars:
                if name in evaluator.constants:
                    setattr(data, name, evaluator.constants[name])
            data.q_internal, data.s = buffers["q_internal"], buffers["s"]
            data.segment_lengths, data.segment_starts = (
                lengths,
                buffers["segment_starts"],
            )
            frame.node_pose = buffers["node_pose"]
            # The shared sampler starts at the first joint, after the 4 by 4 root pose.
            offset = (frame.node_pose.ptr - arena.values.ptr) // 8 + 16
            data.node_pose = arena.view(offset, (shapes["node_pose"][0] - 4, 4))
            data.node_jacobian = buffers["node_jacobian"]
            data.num_cells_array = evaluator.dynamics.cell_count
            data.poses, data.jacobians = (
                buffers["relative_poses"],
                buffers["relative_jacobians"],
            )
            frame.samples = data
            frame.base_transform = evaluator.constants["base_transform"]
            frame.sample_segments, frame.sample_fractions, frame.floating_base = (
                evaluator.sample_segments,
                evaluator.sample_fractions,
                evaluator.floating_base,
            )
            frame.world_poses = (
                buffers["world_poses"] if evaluator.floating_base else data.poses
            )
            frame.world_jacobians = (
                buffers["world_jacobians"]
                if evaluator.floating_base
                else data.jacobians
            )
            frames.append(frame)
        return RecordedLayout(frames, placeholders, arena, outputs)

    def evaluate(self, q, histories, *, parameters=None, output_references=False):
        """Record sample poses and Jacobians in the order of the evaluators.

        Args:
            q: Per-rod generalized configuration arrays (1,Nq).
            histories: Per-rod (node Jacobian, joint adjoints, cell adjoints) histories.
            parameters: Prepared physical parameters per rod, or None for authored lengths.
            output_references: Return buffer references for the next packed stage.
                The default returns Warp arrays.

        Returns:
            List of (poses,jacobians) arrays with each rod's sample and velocity dimensions.
            Call array() on a buffer reference to access its Warp array.
        """
        parameters = [None] * len(self.evaluators) if parameters is None else parameters
        inputs = []
        for evaluator, qi, history, p in zip(
            self.evaluators, q, histories, parameters, strict=True
        ):
            lengths = (
                evaluator.constants["segment_lengths"]
                if p is None
                else p.segment_lengths
            )
            inputs.extend((qi, *history, lengths))
        if self.layout is None:
            self.layout = self._compile(inputs)
        if self._dense:
            descriptors, outputs, _ = self.layout.bind_dense(inputs, self._output_views)
        else:
            descriptors, outputs = self.layout.bind(
                inputs, output_references=output_references
            )
        self.prepare.launch(_PREPARE, descriptors)
        self.jacobian.launch(_COPY_JACOBIAN, descriptors)
        self.samples.launch(_SAMPLES, descriptors)
        return outputs


class _DenseKinematicsBatch(DifferentiableGVSKinematicsBatch):
    """Return batched pose and Jacobian arrays for WarpEvaluator."""

    _dense = True
