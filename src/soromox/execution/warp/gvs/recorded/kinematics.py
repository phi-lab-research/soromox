"""Bind GVS material and strain data to the shared rod sampler."""

from soromox.execution.warp.recording.kinematics import RecordedKinematics
from soromox.execution.warp.recording.kinematics import (
    RecordedKinematicsBatch as DifferentiableGVSKinematicsBatch,
)

from ..operands import GVSFloatingKinematicsOperands, GVSKinematicsOperands

__all__ = ["DifferentiableGVSKinematics", "DifferentiableGVSKinematicsBatch"]


class DifferentiableGVSKinematics(RecordedKinematics):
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
