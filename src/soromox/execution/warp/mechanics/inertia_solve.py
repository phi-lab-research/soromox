"""Retain numerical inertia solves across reuse of a mechanics workspace."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import warp as wp

from ..math.spatial import Vec6d
from ..scheduling import commands as submit
from .coordinate_impedance import (
    CoordinateImpedanceFactors,
    apply_impedance_acceleration_correction,
    retain_impedance_factors,
    solve_impedance_load_kernel,
)
from .dense import solve_dense_load, solve_dense_load_kernel
from .motion import motion_columns as allocated_columns
from .recursive import (
    PlanarRecursiveFactors,
    SpatialRecursiveFactors,
    solve_recursive_load,
    solve_recursive_load_kernel,
)
from .workspace import _MechanicsBuffers


@wp.kernel(enable_backward=False)
def solve_generalized_loads_kernel(
    first_world: int,
    dense_cholesky_factor: wp.array2d[wp.float64],
    recursive_factors: Any,
    motion_columns: wp.array3d[Any],
    impedance_factors: CoordinateImpedanceFactors,
    generalized_loads: wp.array3d[wp.float64],
    num_slots: int,
    boundary_vectors: wp.array3d[Any],
    projected_efforts: wp.array3d[wp.float64],
    solutions: wp.array3d[wp.float64],
) -> None:
    """Apply the factored effective inertia inverse to independent loads.

    Args:
        first_world: Start of the worker partition.
        dense_cholesky_factor: Packed Cholesky factor, empty for recursive solves.
        recursive_factors: Elimination factors shared by all loads.
        motion_columns: Motion columns of the factored tree.
        impedance_factors: Optional factors for coupled coordinate impedance.
        generalized_loads: Generalized forces in (load, world, dof) order.
        num_slots: Number of loads processed concurrently per world.
        boundary_vectors: Recursive scratch per slot, world and block.
        projected_efforts: Impedance scratch per slot, world and direction.
        solutions: Generalized accelerations in (load, world, dof) order.

    Returns:
        None. Each worker reuses its own scratch across successive loads.
    """
    index = wp.tid()
    slot = index // solutions.shape[1]
    world = first_world + index % solutions.shape[1]
    for load in range(slot, generalized_loads.shape[0], num_slots):
        solution = solutions[load]
        for dof in range(solution.shape[1]):
            solution[world, dof] = generalized_loads[
                load, world % generalized_loads.shape[1], dof
            ]
        if dense_cholesky_factor.shape[0] > 0:
            solve_dense_load(dense_cholesky_factor, world, solution)
        else:
            solve_recursive_load(
                recursive_factors,
                motion_columns,
                world,
                boundary_vectors[slot],
                solution,
            )
            if projected_efforts.shape[0] > 0:
                apply_impedance_acceleration_correction(
                    impedance_factors, world, projected_efforts[slot], solution
                )


def _load_scratch(storage: wp.array, num_slots: int) -> wp.array:
    """Provide independent scratch for concurrent load solves.

    Args:
        storage: Spatial or impedance scratch for one load.
        num_slots: Number of loads processed concurrently.

    Returns:
        A view of existing storage for one slot or a larger array for parallel solves.
    """
    shape = (num_slots, *storage.shape)
    if num_slots == 1:
        return storage.reshape(shape)
    return wp.empty(shape, dtype=storage.dtype, device=storage.device)


@dataclass(frozen=True)
class EffectiveInertiaFactors:
    """Reuse the inertia factorization from a completed forward dynamics solve.

    Attributes:
        num_worlds: World count of this model group.
        num_dofs: Generalized velocity width per world.
        dense_cholesky_factor: Packed Cholesky factor for dense solves.
        recursive_factors: Local elimination factors for recursive solves.
        motion_columns: Local motion columns for recursive solves.
        impedance_factors: Reduced factors for coupled coordinate impedance.
    """

    num_worlds: int
    num_dofs: int
    dense_cholesky_factor: wp.array | None = None
    recursive_factors: SpatialRecursiveFactors | PlanarRecursiveFactors | None = None
    motion_columns: wp.array | None = None
    impedance_factors: CoordinateImpedanceFactors | None = None

    @classmethod
    def from_workspace(
        cls, group: _MechanicsBuffers, *, copy: bool
    ) -> EffectiveInertiaFactors:
        """Access the factors of one completed solve.

        Args:
            group: Model group immediately after a successful solve.
            copy: Keep independent numerical factors for later use. With False,
                finish solving loads before reusing the workspace on this stream.

        Returns:
            The effective inertia factors for this model group.
        """
        num_worlds, num_dofs = group.result.shape
        recursive = group.factors
        if recursive is None:
            factor = group.dynamics_workspace.terms
            return cls(
                num_worlds,
                num_dofs,
                dense_cholesky_factor=wp.clone(factor) if copy else factor,
            )

        motion_columns = allocated_columns(group.motion_workspace)
        impedance = (
            group.impedance_workspace.factors
            if group.impedance_workspace is not None
            else None
        )
        if copy:
            saved = (
                PlanarRecursiveFactors()
                if recursive.boundary_vectors.dtype == wp.vec3d
                else SpatialRecursiveFactors()
            )
            saved.elimination_blocks = recursive.elimination_blocks
            saved.block_sources = recursive.block_sources
            saved.local_ldl_factors = wp.clone(recursive.local_ldl_factors)
            saved.inertia_coupling_columns = wp.clone(
                recursive.inertia_coupling_columns
            )
            saved.boundary_vectors = wp.empty_like(recursive.boundary_vectors)
            recursive = saved
            motion_columns = wp.clone(motion_columns)
            if impedance is not None:
                impedance = retain_impedance_factors(impedance)
        return cls(
            num_worlds,
            num_dofs,
            recursive_factors=recursive,
            motion_columns=motion_columns,
            impedance_factors=impedance,
        )

    def _validate_loads(
        self, loads: wp.array, solutions: wp.array, *, ndim: int
    ) -> None:
        """Check the layouts before launching a factored solve.

        Args:
            loads: Shared or per-world loads, optionally with a load axis.
            solutions: Independent output for each world.
            ndim: Expected number of axes, including worlds and DOFs.
        Returns:
            None. Reject invalid buffers before launching a kernel.

        Raises:
            ValueError: If the input or destination cannot represent this solve.
        """
        device = (
            self.dense_cholesky_factor.device
            if self.dense_cholesky_factor is not None
            else self.motion_columns.device
        )
        if (
            loads.ndim != ndim
            or loads.shape[0] not in (1, self.num_worlds)
            or loads.shape[-1] != self.num_dofs
            or solutions.shape != (self.num_worlds, *loads.shape[1:])
            or loads.device != device
            or solutions.device != device
            or loads.dtype
            not in ((wp.float32, wp.float64) if ndim == 2 else (wp.float64,))
            or solutions.dtype != wp.float64
        ):
            raise ValueError(
                "Expected matching generalized loads and double precision solutions"
            )
        if not loads.size:
            return
        if not loads.is_contiguous or not solutions.is_contiguous:
            raise ValueError("Generalized loads and solutions must be contiguous")
        if (
            loads.ptr < solutions.ptr + solutions.size * 8
            and solutions.ptr
            < loads.ptr + loads.size * (4 if loads.dtype == wp.float32 else 8)
        ):
            raise ValueError("Generalized loads and solutions must be independent")

    def solve_generalized_load(
        self, generalized_load: wp.array, solution: wp.array
    ) -> None:
        """Apply the inverse effective inertia to one load or adjoint per world.

        Args:
            generalized_load: Shared or per-world generalized forces or adjoints.
            solution: Independent double precision storage for each world.

        Returns:
            None. Write the solution for each world.
        """
        self._validate_loads(generalized_load, solution, ndim=2)
        if not generalized_load.size:
            return
        if self.dense_cholesky_factor is not None:
            kernel = solve_dense_load_kernel
            inputs = [self.dense_cholesky_factor]
        else:
            kernel = solve_recursive_load_kernel
            inputs = [self.recursive_factors, self.motion_columns]
            if self.impedance_factors is not None:
                kernel = solve_impedance_load_kernel
                inputs.append(self.impedance_factors)
        submit.launch(
            kernel,
            self.num_worlds,
            inputs=[*inputs, generalized_load],
            outputs=[solution],
            device=solution.device,
            block_dim=32,
        )

    def solve_generalized_loads(
        self,
        generalized_loads: wp.array,
        solutions: wp.array,
        *,
        max_concurrent_loads: int | None = None,
        world_batch: submit.WorldBatch | None = None,
    ) -> None:
        """Solve independent generalized loads with the same effective inertia.

        Args:
            generalized_loads: Contiguous double precision forces of shape (1 or W, K, nv).
            solutions: Independent double precision destination of shape (W, K, nv).
            max_concurrent_loads: Limit on simultaneous loads per world. Defaults
                to one on CPU and all loads on CUDA.
            world_batch: Optional ordered kernel launches for the same worlds.

        Returns:
            None. Write the accelerations to the supplied destination.

        Raises:
            ValueError: If the arrays overlap, their layouts differ from the
                factorization or the concurrency limit is invalid.
        """
        self._validate_loads(generalized_loads, solutions, ndim=3)
        device = solutions.device
        if max_concurrent_loads is not None and (
            type(max_concurrent_loads) is not int or max_concurrent_loads < 1
        ):
            raise ValueError("max_concurrent_loads must be a positive integer")
        num_loads = generalized_loads.shape[1]
        if not num_loads or not self.num_dofs:
            return
        if num_loads == 1 and world_batch is None:
            self.solve_generalized_load(
                generalized_loads.reshape((generalized_loads.shape[0], self.num_dofs)),
                solutions.reshape((self.num_worlds, self.num_dofs)),
            )
            return
        num_slots = min(
            num_loads, max_concurrent_loads or (1 if device.is_cpu else num_loads)
        )
        if world_batch is not None:
            num_slots = 1
        projected_efforts = None
        boundary_vectors = wp.array(dtype=Vec6d, ndim=3)
        if self.recursive_factors is not None:
            boundary_vectors = _load_scratch(
                self.recursive_factors.boundary_vectors, num_slots
            )
            if self.impedance_factors is not None:
                projected_efforts = _load_scratch(
                    self.impedance_factors.projected_effort, num_slots
                )
        inputs = [
            self.dense_cholesky_factor,
            self.recursive_factors
            if self.recursive_factors is not None
            else SpatialRecursiveFactors(),
            self.motion_columns
            if self.motion_columns is not None
            else wp.array(dtype=Vec6d, ndim=3),
            self.impedance_factors
            if self.impedance_factors is not None
            else CoordinateImpedanceFactors(),
            generalized_loads.transpose((1, 0, 2)),
            num_slots,
            boundary_vectors,
            projected_efforts,
        ]
        outputs = [solutions.transpose((1, 0, 2))]
        if world_batch is not None:
            world_batch.launch(
                solve_generalized_loads_kernel, inputs=inputs, outputs=outputs
            )
            return
        submit.launch(
            solve_generalized_loads_kernel,
            num_slots * self.num_worlds,
            inputs=[0, *inputs],
            outputs=outputs,
            device=device,
            block_dim=32,
        )


@dataclass(frozen=True)
class ForwardDynamicsStage:
    """Retain one trial acceleration and its inertia factors for mixed derivatives.

    Attributes:
        acceleration: Private copy of the primal acceleration in velocity order.
        factors: Private inertia factors at the same state.
    """

    acceleration: wp.array
    factors: EffectiveInertiaFactors

    @classmethod
    def capture(cls, group: _MechanicsBuffers) -> ForwardDynamicsStage:
        """Copy one forward dynamics stage before its workspace is reused.

        Args:
            group: Primal storage for this model group.

        Returns:
            Private acceleration and factors in double precision.
        """
        return cls(
            wp.clone(group.result),
            EffectiveInertiaFactors.from_workspace(group, copy=True),
        )
