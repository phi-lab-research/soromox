"""Retain numerical inertia solves across reuse of a mechanics workspace."""

from dataclasses import dataclass
from typing import Any

import warp as wp

from .. import commands as submit
from .coordinate_impedance import retain_impedance_factors, solve_impedance_load_kernel
from .dense import solve_dense_load_kernel
from .recursive import RecursiveFactors, solve_recursive_load_kernel
from .workspace import _MechanicsBuffers


@dataclass(frozen=True)
class DynamicsFactors:
    """Store a dense or recursive dynamics solve for additional loads.

    Attributes:
        kernel: Native solve for the selected dynamics method.
        operands: Private factors and scratch with immutable layout tables.
    """

    kernel: Any
    operands: tuple[Any, ...]

    @classmethod
    def capture(cls, group: _MechanicsBuffers) -> "DynamicsFactors":
        """Detach a completed solve from its temporary storage.

        Args:
            group: Model group immediately after a successful solve.

        Returns:
            Factors that remain valid after reuse of the primal workspace.
        """
        if group.factors is None:
            kernel = solve_dense_load_kernel
            operands = [wp.clone(group.dynamics_workspace.terms)]
        else:
            # A later primal can reuse the workspace while this record is live.
            saved = RecursiveFactors()
            saved.elimination_blocks = group.factors.elimination_blocks
            saved.block_sources = group.factors.block_sources
            saved.local_ldl_factors = wp.clone(group.factors.local_ldl_factors)
            saved.inertia_coupling_columns = wp.clone(
                group.factors.inertia_coupling_columns
            )
            saved.boundary_vectors = wp.empty_like(group.factors.boundary_vectors)
            kernel = solve_recursive_load_kernel
            operands = [saved, wp.clone(group.motion_workspace.motion_columns)]
            if group.impedance_workspace is not None:
                kernel = solve_impedance_load_kernel
                operands.append(
                    retain_impedance_factors(group.impedance_workspace.factors)
                )
        return cls(kernel, tuple(operands))

    def solve(self, generalized_load: wp.array, result: wp.array) -> None:
        """Apply the inverse effective inertia without repeating elimination.

        Args:
            generalized_load: Shared or per-world generalized forces.
            result: Independent double precision storage for each world.

        Returns:
            None. Write the solutions on the result device.
        """
        submit.launch(
            self.kernel,
            result.shape[0],
            inputs=[*self.operands, generalized_load],
            outputs=[result],
            device=result.device,
        )


@dataclass(frozen=True)
class ForwardDynamicsStage:
    """Retain one trial acceleration and its inertia factors for mixed derivatives.

    Attributes:
        acceleration: Private copy of the primal acceleration in velocity order.
        factors: Private inertia factors at the same state.
    """

    acceleration: wp.array
    factors: DynamicsFactors

    @classmethod
    def capture(cls, group: _MechanicsBuffers) -> "ForwardDynamicsStage":
        """Copy one forward dynamics stage before its workspace is reused.

        Args:
            group: Primal storage for this model group.

        Returns:
            Private acceleration and factors in double precision.
        """
        return cls(wp.clone(group.result), DynamicsFactors.capture(group))
