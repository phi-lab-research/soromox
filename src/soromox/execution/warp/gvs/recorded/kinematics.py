"""Retained GVS contact kinematics sharing the ordinary sample formulas."""

import numpy as np
import warp as wp

from ...common.floating_kinematics import (
    _compose_spatial_jacobians_at,
    _compose_spatial_poses_at,
)
from ..kinematics import (
    GVSSamplesData,
    _load_node_pose,
    _relative_pose_from_inverse_adjoint,
    _store_node_pose,
    gvs_samples_at,
    material_samples_kernel,
    segment_starts_kernel,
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


@wp.kernel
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


@wp.kernel
def _internal_jacobians(
    source: wp.array3d[wp.float64], base: int, output: wp.array2d[wp.float64]
):
    """Copy internal columns into the ordinary sample evaluator's layout.

    Args:
        source: Retained node body Jacobians, including root, (nodes,6,Nv).
        base: Number of base velocity columns, zero or six.
        output: Internal Jacobians without root, ((nodes-1)*6,Ni).

    Returns:
        None. Writes one independent output entry per thread.
    """
    row, column = wp.tid()
    output[row, column] = source[1 + row // 6, row % 6, base + column]


@wp.kernel
def _evaluate(data: GVSSamplesData):
    """Evaluate retained samples using the shared GVS pose/Jacobian formulas.

    Args:
        data: Sample inputs, retained node histories and fresh output arrays.

    Returns:
        None. Writes sampled poses and internal inertial Jacobians.
    """
    sample = wp.tid()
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


@wp.kernel
def _floating(
    q: wp.array2d[wp.float64],
    relative: wp.array4d[wp.float64],
    internal: wp.array4d[wp.float64],
    poses: wp.array4d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Compose floating-base poses and Jacobians through shared operators.

    Args:
        q: Generalized configuration with scalar-last quaternion and translation.
        relative: Retained base-relative sample transforms (1,S,4,4).
        internal: Internal sample Jacobians (1,S,6,Ni).
        poses: Output world transforms (1,S,4,4).
        jacobians: Output augmented Jacobians (1,S,6,Nv).

    Returns:
        None. Writes world poses and full generalized-velocity Jacobians.
    """
    sample = wp.tid()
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
        dynamics = self.dynamics
        nodes, joints, cells = history
        lengths = (
            self.constants["segment_lengths"]
            if parameters is None
            else parameters.segment_lengths
        )
        starts = wp.empty(
            len(lengths) + 1, dtype=wp.float64, device=self.device, requires_grad=True
        )
        samples = wp.empty(
            (1, self.count), dtype=wp.float64, device=self.device, requires_grad=True
        )
        wp.launch(
            segment_starts_kernel, starts.shape, [lengths, starts], device=self.device
        )
        wp.launch(
            material_samples_kernel,
            self.count,
            [lengths, starts, self.segments, self.fractions, samples],
            device=self.device,
        )
        poses = wp.empty(
            (nodes.shape[0] * 4, 4),
            dtype=wp.float64,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            _poses,
            1,
            [self.constants["base_transform"], joints, cells, dynamics.cells, poses],
            device=self.device,
        )
        internal = wp.empty(
            ((nodes.shape[0] - 1) * 6, dynamics.internal),
            dtype=wp.float64,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            _internal_jacobians,
            internal.shape,
            [nodes, 6 if self.floating else 0, internal],
            device=self.device,
        )
        data = GVSSamplesData()
        data.strain = self.sample_strain
        data.q = q.flatten()[-dynamics.internal :].reshape((1, dynamics.internal))
        data.s, data.segment_lengths, data.segment_starts = samples, lengths, starts
        data.node_pose, data.node_jacobian = poses[4:], internal
        data.num_cells_array = dynamics.cell_count
        for name in GVSSamplesData.vars:
            if name in self.constants and name != "segment_lengths":
                setattr(data, name, self.constants[name])
        data.poses = wp.empty(
            (1, self.count, 4, 4),
            dtype=wp.float64,
            device=self.device,
            requires_grad=True,
        )
        data.jacobians = wp.empty(
            (1, self.count, 6, dynamics.internal),
            dtype=wp.float64,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(_evaluate, self.count, [data], device=self.device)
        if not self.floating:
            return data.poses, data.jacobians
        world = wp.empty_like(data.poses, requires_grad=True)
        jacobians = wp.empty(
            (1, self.count, 6, dynamics.velocities),
            dtype=wp.float64,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            _floating,
            self.count,
            [q, data.poses, data.jacobians, world, jacobians],
            device=self.device,
        )
        return world, jacobians
