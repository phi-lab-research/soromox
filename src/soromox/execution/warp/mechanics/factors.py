"""Retain numerical inertia solves across reuse of a mechanics workspace."""

from dataclasses import dataclass
from typing import Any

import warp as wp

from .. import commands as submit
from .coupling import retain_coupling, solve_coupled_load_kernel
from .dense import solve_dense_inertia_kernel
from .recursive import RecursiveFactors, solve_recursive_inertia_kernel
from .workspace import _Buffers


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
    def capture(cls, group: _Buffers) -> "DynamicsFactors":
        """Detach a completed solve from its temporary storage.

        Args:
            group: Model group immediately after a successful solve.

        Returns:
            Factors that remain valid after reuse of the primal workspace.
        """
        if group.factors is None:
            kernel = solve_dense_inertia_kernel
            operands = [wp.clone(group.dynamics.terms)]
        else:
            # A later primal can reuse the workspace while this record is live.
            saved = RecursiveFactors()
            saved.blocks = group.factors.blocks
            saved.sources = group.factors.sources
            saved.diagonal = wp.clone(group.factors.diagonal)
            saved.coupling = wp.clone(group.factors.coupling)
            saved.load = wp.empty_like(group.factors.load)
            kernel = solve_recursive_inertia_kernel
            operands = [saved, wp.clone(group.path.columns)]
            if group.coupling is not None:
                kernel = solve_coupled_load_kernel
                operands.append(retain_coupling(group.coupling.factors))
        return cls(kernel, tuple(operands))

    def solve(self, seed: wp.array, result: wp.array) -> None:
        """Apply the inverse effective inertia without repeating elimination.

        Args:
            seed: Shared or per-world generalized forces.
            result: Independent double precision storage for each world.

        Returns:
            None. Write the solutions on the result device.
        """
        submit.launch(
            self.kernel,
            result.shape[0],
            inputs=[*self.operands, seed],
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
    def capture(cls, group: _Buffers) -> "ForwardDynamicsStage":
        """Copy one forward dynamics stage before its workspace is reused.

        Args:
            group: Primal storage for this model group.

        Returns:
            Private acceleration and factors in double precision.
        """
        return cls(wp.clone(group.result), DynamicsFactors.capture(group))
