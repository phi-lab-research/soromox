"""Retained GVS contact kinematics sharing the ordinary sample formulas."""

import math

import numpy as np
import warp as wp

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
    GVSSamplesData,
    _load_node_pose,
    _relative_pose_from_inverse_adjoint,
    _store_node_pose,
    gvs_samples_at,
    material_sample_at,
    segment_start_at,
)
from ..operands import GVSFloatingKinematicsOperands, GVSKinematicsOperands
from ..strain_parameterization import GVSStrainData


@wp.func
def _advance_pose(
    poses: wp.array2d[wp.float64], node: int, adjoint: wp.array2d[wp.float64], item: int
):
    """Advance one retained pose using a shared inverse-adjoint conversion.

    Args:
        poses: Flattened retained transform history, including the root.
        node: Destination node index; node-1 is the retained parent.
        adjoint: Flattened joint or cell inverse adjoints.
        item: Joint or cell index within adjoint.

    Returns:
        None. Writes the destination transform without overwriting its parent.
    """
    previous = _load_node_pose(poses, node - 1)
    relative = _relative_pose_from_inverse_adjoint(adjoint, item * 6)
    _store_node_pose(poses, node, previous * relative)


@wp.func
def _poses(
    base: wp.array2d[wp.float64],
    joints: wp.array2d[wp.float64],
    cells: wp.array2d[wp.float64],
    count: int,
    poses: wp.array2d[wp.float64],
):
    """Build retained base-relative transforms for one rod.

    Args:
        base: Fixed 4-by-4 base transform.
        joints: Retained joint inverse adjoints.
        cells: Retained cell inverse adjoints.
        count: Integration cells per segment.
        poses: Flattened output transforms, including the root (nodes*4,4).

    Returns:
        None. Writes each transform exactly once in chain order.
    """
    _store_node_pose(poses, 0, _load_node_pose(base, 0))
    for node in range(1, poses.shape[0] // 4):
        segment = (node - 1) // (count + 1)
        local = (node - 1) % (count + 1)
        if local == 0:
            _advance_pose(poses, node, joints, segment)
        else:
            _advance_pose(poses, node, cells, segment * count + local - 1)


@wp.func
def _internal_jacobians(
    source: wp.array3d[wp.float64],
    base: int,
    output: wp.array2d[wp.float64],
    index: int,
):
    """Copy internal columns into the ordinary sample evaluator's layout.

    Args:
        source: Retained node body Jacobians, including root, (nodes,6,Nv).
        base: Number of base velocity columns, zero or six.
        output: Internal Jacobians without root, ((nodes-1)*6,Ni).
        index: Flattened output entry.

    Returns:
        None. Writes one independent output entry per thread.
    """
    row, column = index // output.shape[1], index % output.shape[1]
    output[row, column] = source[1 + row // 6, row % 6, base + column]


@wp.func
def _evaluate(data: GVSSamplesData, sample: int):
    """Evaluate retained samples using the shared GVS pose/Jacobian formulas.

    Args:
        data: Sample inputs, retained node histories and fresh output arrays.
        sample: Material sample index.

    Returns:
        None. Writes sampled poses and internal inertial Jacobians.
    """
    gvs_samples_at(
        data.strain,
        0,
        sample,
        data.q,
        data.s,
        data.link_local_to_global,
        data.link_global_to_local,
        data.link_basis_rows,
        data.link_reference_z1,
        data.link_reference_z2,
        data.segment_lengths,
        data.segment_starts,
        data.integration_points,
        data.basis_type_index,
        data.basis_active_params,
        data.basis_order_params,
        data.magnus_points,
        data.scale_rotations_array,
        data.epsilons,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
        data.poses,
        data.jacobians,
    )


@wp.func
def _floating(
    q: wp.array2d[wp.float64],
    relative: wp.array4d[wp.float64],
    internal: wp.array4d[wp.float64],
    poses: wp.array4d[wp.float64],
    jacobians: wp.array4d[wp.float64],
    sample: int,
):
    """Compose floating-base poses and Jacobians through shared operators.

    Args:
        q: Generalized configuration with scalar-last quaternion and translation.
        relative: Retained base-relative sample transforms (1,S,4,4).
        internal: Internal sample Jacobians (1,S,6,Ni).
        poses: Output world transforms (1,S,4,4).
        jacobians: Output augmented Jacobians (1,S,6,Nv).
        sample: Material sample index.

    Returns:
        None. Writes world poses and full generalized-velocity Jacobians.
    """
    _compose_spatial_poses_at(0, sample, q, relative, poses)
    _compose_spatial_jacobians_at(0, sample, q, relative, internal, jacobians)


class DifferentiableGVSKinematics:
    """Evaluate material samples from an existing recorded dynamics history.

    Sample identities are fixed segment/fraction pairs. Physical abscissae follow
    design length updates; no dynamics kernels or strain formulas are duplicated.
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
        self.dynamics = dynamics
        self.device = dynamics.device
        self.floating = bool(model.floating_base)
        operands = (
            GVSFloatingKinematicsOperands.from_model(model, block_dim=1).relative
            if self.floating
            else GVSKinematicsOperands.from_model(model, block_dim=1)
        )
        lengths = np.asarray(model.segment_lengths)
        starts = np.concatenate(([0.0], np.cumsum(lengths)))
        samples = np.asarray(samples, dtype=np.float64)
        if (
            samples.ndim != 1
            or not len(samples)
            or not np.all(np.isfinite(samples))
            or np.any(samples < 0)
            or np.any(samples > starts[-1])
        ):
            raise ValueError("Samples must be finite and inside the original rod")
        segments = np.clip(
            np.searchsorted(starts, samples, side="left") - 1, 0, len(lengths) - 1
        )
        self.segments = wp.array(segments, dtype=wp.int32, device=self.device)
        self.fractions = wp.array(
            (samples - starts[segments]) / lengths[segments],
            dtype=wp.float64,
            device=self.device,
        )
        self.count = len(samples)
        self.constants = dict(dynamics.arrays)
        self.sample_strain = GVSStrainData()
        for name, field in GVSStrainData.vars.items():
            value = getattr(dynamics.strain, name)
            if value is None:
                value = wp.empty(
                    (0,) * field.type.ndim, dtype=field.type.dtype, device=self.device
                )
            setattr(self.sample_strain, name, value)
        self.sample_strain.mapping = self.constants["link_local_to_global"]
        self.sample_strain.global_coordinates = 1
        for name in (
            "base_transform",
            "integration_points",
            "basis_active_params",
            "basis_order_params",
            "magnus_points",
        ):
            self.constants[name] = wp.array(
                np.asarray(getattr(operands, name)),
                dtype=wp.float64,
                device=self.device,
            )
        self.constants["basis_type_index"] = wp.array(
            np.asarray(operands.basis_type_index), dtype=wp.int32, device=self.device
        )
        for name, values, dtype in (
            (
                "scale_rotations_array",
                [int(operands.scale_rotational_basis_by_length)],
                wp.int32,
            ),
            (
                "epsilons",
                [float(operands.global_eps), float(operands.tangent_eps)],
                wp.float64,
            ),
        ):
            self.constants[name] = wp.array(values, dtype=dtype, device=self.device)

    def evaluate(self, q, history, *, parameters=None):
        """Record sample kinematics from retained dynamics outputs.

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


@wp.struct
class _KinematicsData:
    """One rod's inputs and retained buffers in a packed kinematics schedule.

    Attributes:
        sample: Shared sample evaluator operands and relative outputs.
        q: Full generalized configuration (1,Nq).
        nodes: Retained body Jacobians (nodes,6,Nv).
        joints: Retained joint inverse adjoints.
        cells: Retained cell inverse adjoints.
        base: Fixed base transform (4,4).
        poses: Node transforms including the root (nodes*4,4).
        segments: Fixed segment identity for each material sample.
        fractions: Fixed normalized material coordinates.
        cell_count: Integration cells per segment.
        floating: Whether the configuration includes a spatial floating base.
        world_poses: Final sample poses (1,S,4,4).
        world_jacobians: Final inertial Jacobians (1,S,6,Nv).
    """

    sample: GVSSamplesData
    q: wp.array2d[wp.float64]
    nodes: wp.array3d[wp.float64]
    joints: wp.array2d[wp.float64]
    cells: wp.array2d[wp.float64]
    base: wp.array2d[wp.float64]
    poses: wp.array2d[wp.float64]
    segments: wp.array[wp.int32]
    fractions: wp.array[wp.float64]
    cell_count: int
    floating: bool
    world_poses: wp.array4d[wp.float64]
    world_jacobians: wp.array4d[wp.float64]


@wp.func
def _prepare_kinematics(frame: _KinematicsData, index: int):
    """Prepare each rod's retained coordinates, boundaries and node poses.

    Args:
        frame: Descriptor for one rod with fresh workspace.
        index: Whole-rod work index, always zero.

    Returns:
        None. Writes independent geometry buffers in dependency order.
    """
    data = frame.sample
    offset = 7 if frame.floating else 0
    for i in range(data.q.shape[1]):
        data.q[0, i] = frame.q[0, offset + i]
    for i in range(data.segment_starts.shape[0]):
        data.segment_starts[i] = segment_start_at(data.segment_lengths, i)
    _poses(frame.base, frame.joints, frame.cells, frame.cell_count, frame.poses)


@wp.func
def _copy_kinematics_jacobian(frame: _KinematicsData, index: int):
    """Copy one internal node-Jacobian entry from retained dynamics.

    Args:
        frame: Descriptor with source body Jacobians and internal output storage.
        index: Flattened output entry in this rod.

    Returns:
        None. Writes one independent scalar entry.
    """
    _internal_jacobians(
        frame.nodes, 6 if frame.floating else 0, frame.sample.node_jacobian, index
    )


@wp.func
def _sample_kinematics(frame: _KinematicsData, index: int):
    """Evaluate one material sample and compose its floating-base frame.

    Args:
        frame: Retained rod geometry and sample inputs/outputs.
        index: Material sample index within this rod.

    Returns:
        None. Writes relative sample intermediates and final poses/Jacobians.
    """
    data = frame.sample
    segment = frame.segments[index]
    data.s[0, index] = material_sample_at(
        data.segment_lengths, data.segment_starts, segment, frame.fractions[index]
    )
    _evaluate(data, index)
    if frame.floating:
        _floating(
            frame.q,
            data.poses,
            data.jacobians,
            frame.world_poses,
            frame.world_jacobians,
            index,
        )


_PREPARE = make_recorded_kernel(_prepare_kinematics, _KinematicsData)
_COPY_JACOBIAN = make_recorded_kernel(_copy_kinematics_jacobian, _KinematicsData)
_SAMPLES = make_recorded_kernel(_sample_kinematics, _KinematicsData)


class DifferentiableGVSKinematicsBatch:
    """Retain heterogeneous sample kinematics with three shared launches.

    Each evaluation owns a fresh packed workspace. Model identity, rod sizes,
    sample counts, and physical parameter ownership may differ across instances.
    """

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
        if any(e.device != self.device for e in self.evaluators):
            raise ValueError("All evaluators must use the same device")
        self.shapes = []
        for e in self.evaluators:
            d = e.dynamics
            nodes = d.shapes["jac"][0]
            shapes = {
                "q": (1, d.internal),
                "starts": (d.segments + 1,),
                "samples": (1, e.count),
                "poses": (nodes * 4, 4),
                "jacobian": ((nodes - 1) * 6, d.internal),
                "relative_poses": (1, e.count, 4, 4),
                "relative_jacobians": (1, e.count, 6, d.internal),
            }
            if e.floating:
                shapes.update(
                    world_poses=(1, e.count, 4, 4),
                    world_jacobians=(1, e.count, 6, d.velocities),
                )
            self.shapes.append(shapes)
        self.size = sum(
            math.prod(shape) for shapes in self.shapes for shape in shapes.values()
        )
        self.prepare = RecordedWork([1] * len(self.evaluators), device=self.device)
        self.jacobian = RecordedWork(
            [math.prod(s["jacobian"]) for s in self.shapes], device=self.device
        )
        self.samples = RecordedWork(
            [e.count for e in self.evaluators], device=self.device
        )
        self.layout = None

    def _compile(self, inputs):
        """Compile nested descriptor bindings once for the heterogeneous input shapes.

        Args:
            inputs: Flattened per-rod (q,nodes,joints,cells,lengths) arrays.

        Returns:
            RecordedLayout exposing final poses and inertial Jacobians per rod.
        """
        placeholders = [recorded_placeholder(a) for a in inputs]
        for i, e in enumerate(self.evaluators):
            d = e.dynamics
            expected = (
                (1, d.internal + (7 if e.floating else 0)),
                d.shapes["jac"],
                d.shapes["ja"],
                d.shapes["ca"],
                (d.segments,),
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
        for i, (e, shapes) in enumerate(zip(self.evaluators, self.shapes, strict=True)):
            frame = _KinematicsData()
            frame.q, frame.nodes, frame.joints, frame.cells, lengths = placeholders[
                5 * i : 5 * i + 5
            ]
            buffers = {name: arena.empty(shape) for name, shape in shapes.items()}
            data = GVSSamplesData()
            data.strain = e.sample_strain
            for name in GVSSamplesData.vars:
                if name in e.constants:
                    setattr(data, name, e.constants[name])
            data.q, data.s = buffers["q"], buffers["samples"]
            data.segment_lengths, data.segment_starts = lengths, buffers["starts"]
            frame.poses = buffers["poses"]
            offset = (frame.poses.ptr - arena.values.ptr) // 8 + 16
            data.node_pose = arena.view(offset, (shapes["poses"][0] - 4, 4))
            data.node_jacobian = buffers["jacobian"]
            data.num_cells_array = e.dynamics.cell_count
            data.poses, data.jacobians = (
                buffers["relative_poses"],
                buffers["relative_jacobians"],
            )
            frame.sample = data
            frame.base, frame.cell_count = (
                e.constants["base_transform"],
                e.dynamics.cells,
            )
            frame.segments, frame.fractions, frame.floating = (
                e.segments,
                e.fractions,
                e.floating,
            )
            frame.world_poses = buffers["world_poses"] if e.floating else data.poses
            frame.world_jacobians = (
                buffers["world_jacobians"] if e.floating else data.jacobians
            )
            frames.append(frame)
        return RecordedLayout(
            frames, placeholders, arena, ("world_poses", "world_jacobians")
        )

    def evaluate(self, q, histories, *, parameters=None, output_references=False):
        """Record sample values for all rods without grouping by model identity.

        Args:
            q: Per-rod generalized configuration arrays (1,Nq).
            histories: Per-rod (node Jacobian, joint adjoints, cell adjoints) histories.
            parameters: Prepared physical parameters per rod, or None for authored lengths.
            output_references: Return retained buffer references for another packed stage;
                False exposes ordinary Warp arrays.

        Returns:
            List of (poses,jacobians) arrays with each rod's sample and velocity dimensions.
            With output_references, entries are retained bindings; array() exposes native arrays.
        """
        parameters = [None] * len(self.evaluators) if parameters is None else parameters
        inputs = []
        for e, qi, history, p in zip(
            self.evaluators, q, histories, parameters, strict=True
        ):
            lengths = e.constants["segment_lengths"] if p is None else p.segment_lengths
            inputs.extend((qi, *history, lengths))
        if self.layout is None:
            self.layout = self._compile(inputs)
        descriptors, outputs = self.layout.bind(
            inputs, output_references=output_references
        )
        self.prepare.launch(_PREPARE, descriptors)
        self.jacobian.launch(_COPY_JACOBIAN, descriptors)
        self.samples.launch(_SAMPLES, descriptors)
        return outputs
