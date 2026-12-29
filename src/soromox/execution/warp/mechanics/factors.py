"""Retain numerical inertia solves across reuse of a mechanics workspace."""

from dataclasses import dataclass
from typing import Any

import warp as wp

from .. import commands as submit
from ..math.spatial import Vec6d
from .coordinate_impedance import (
    CoordinateImpedanceFactors,
    correct_impedance_load,
    retain_impedance_factors,
    solve_impedance_load_kernel,
)
from .dense import solve_dense_load, solve_dense_load_kernel
from .recursive import (
    RecursiveFactors,
    solve_recursive_load_kernel,
    solve_response_column,
)
from .workspace import _MechanicsBuffers


@wp.kernel(enable_backward=False)
def solve_columns_kernel(
    dense: wp.array2d[wp.float64],
    tree: RecursiveFactors,
    motion_columns: wp.array3d[Vec6d],
    impedance: CoordinateImpedanceFactors,
    boundaries: wp.array3d[Vec6d],
    efforts: wp.array3d[wp.float64],
    loads: wp.array3d[wp.float64],
    results: wp.array3d[wp.float64],
) -> None:
    """Solve independent loads against one retained factorization per world.

    Args:
        dense: Cholesky factors or an empty array for a tree solve.
        tree: Recursive elimination factors.
        motion_columns: Motion columns of the factored tree.
        impedance: Optional implicit correction.
        boundaries: Boundary scratch per load, world and block.
        efforts: Scratch per load, world and nonlocal direction.
        loads: Generalized force rows per load and world.
        results: Independent acceleration destinations in the same order.

    Returns:
        None. Write the solved columns in place.
    """
    column, world = wp.tid()
    result = results[column]
    for i in range(result.shape[1]):
        result[world, i] = loads[column, world % loads.shape[1], i]
    if dense.shape[0] > 0:
        solve_dense_load(dense, result, world)
    else:
        solve_response_column(tree, motion_columns, boundaries[column], world, result)
        if efforts.shape[0] > 0:
            local = CoordinateImpedanceFactors()
            local.impedance_factor = impedance.impedance_factor
            local.impedance_response = impedance.impedance_response
            local.reduced_cholesky_factor = impedance.reduced_cholesky_factor
            local.projected_effort = efforts[column]
            correct_impedance_load(local, world, result)


@dataclass(frozen=True)
class DynamicsFactors:
    """Store a dense or recursive dynamics solve for additional loads.

    Attributes:
        kernel: Native solve for the selected dynamics method.
        operands: Private factors and scratch with immutable layout tables.
        num_dofs: Velocity width per load.
    """

    kernel: Any
    operands: tuple[Any, ...]
    num_dofs: int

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
        return cls(kernel, tuple(operands), group.result.shape[1])

    def solve_columns(self, loads: wp.array, result: wp.array) -> None:
        """Solve a batch of load columns using the saved factors.

        Args:
            loads: Contiguous double precision forces with shape (1 or W, K, nv).
            result: Contiguous independent double precision destination of shape (W, K, nv).

        Raises:
            ValueError: If dimensions, precision or device disagree.

        Returns:
            None. Write all response columns into result.
        """
        dense = columns = boundaries = efforts = None
        tree = RecursiveFactors()
        impedance = CoordinateImpedanceFactors()
        if self.kernel is solve_dense_load_kernel:
            dense = self.operands[0]
            worlds, dofs = dense.shape[0], self.num_dofs
            device = dense.device
        else:
            tree, columns = self.operands[:2]
            worlds, dofs, _ = tree.local_ldl_factors.shape
            device = columns.device
        if (
            loads.ndim != 3
            or loads.shape[0] not in (1, worlds)
            or loads.shape[2] != dofs
            or result.shape != (worlds, loads.shape[1], dofs)
            or any(x.dtype != wp.float64 or x.device != device for x in (loads, result))
        ):
            raise ValueError("Expected matching double precision load columns")
        count = loads.shape[1]
        if not count or not dofs:
            return
        if not loads.is_contiguous or not result.is_contiguous:
            raise ValueError("Response columns require contiguous arrays")
        if (
            loads.ptr < result.ptr + 8 * result.size
            and result.ptr < loads.ptr + 8 * loads.size
        ):
            raise ValueError("Response loads and destination must be independent")
        if count == 1:
            self.solve(
                loads.reshape((loads.shape[0], dofs)), result.reshape((worlds, dofs))
            )
            return
        if dense is None:
            boundaries = wp.empty(
                (count, *tree.boundary_vectors.shape), dtype=Vec6d, device=device
            )
            if len(self.operands) == 3:
                impedance = self.operands[2]
                efforts = wp.empty(
                    (count, *impedance.projected_effort.shape),
                    dtype=wp.float64,
                    device=device,
                )
        submit.launch(
            solve_columns_kernel,
            (count, worlds),
            inputs=[
                dense,
                tree,
                columns,
                impedance,
                boundaries,
                efforts,
                loads.transpose((1, 0, 2)),
            ],
            outputs=[result.transpose((1, 0, 2))],
            device=device,
        )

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
