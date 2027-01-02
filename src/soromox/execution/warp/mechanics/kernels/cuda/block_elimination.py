"""Bind the cooperative CUDA factorization to Warp's recursive workspaces."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import warp as wp

from .....status import StatusCode
from ....scheduling.cuda.ranges import aligned_thread_count
from ...assembly import DynamicsWorkspace
from ...motion import MotionWorkspace
from ...recursive import (
    PlanarBlockSiteContributions,
    PlanarRecursiveFactors,
    SpatialBlockSiteContributions,
    SpatialRecursiveFactors,
)


# One CUDA warp per thread block. Limit shared storage to support multiple
# resident blocks. Wider systems use the same algorithm in device memory.
@dataclass(frozen=True)
class EliminationConfig:
    """Describe one CUDA kernel and its storage requirements.

    Attributes:
        threads_per_group: Threads per world on the same branch.
        shared_width: Maximum number of local coordinates in shared memory.
        is_planar: Restrict the parent motion to the xy plane.
        block_dim: One hardware warp per block for the synchronization mask.
    """

    threads_per_group: int
    shared_width: int
    is_planar: bool = False
    block_dim: ClassVar[int] = 32

    @property
    def groups(self) -> int:
        """Count the cooperative groups in one CUDA block.

        Returns:
            Number of independent worlds per thread block.
        """
        return self.block_dim // self.threads_per_group

    def launch_width(self, num_worlds: int) -> int:
        """Pad cooperative launches to keep branches in separate blocks.

        Args:
            num_worlds: Number of worlds sharing this schedule.

        Returns:
            Thread count along the world dimension.
        """
        if self.threads_per_group == 1:
            return num_worlds
        return self.recovery_width(num_worlds)

    def recovery_width(self, num_worlds: int) -> int:
        """Align each branch to a CUDA warp, including scalar groups.

        Args:
            num_worlds: Number of worlds sharing this schedule.

        Returns:
            Padded thread count shared by launch and recovery indexing.
        """
        return aligned_thread_count(num_worlds, self.threads_per_group)

    def scratch_size(self, width: int) -> int:
        """Reserve overflow for the parent coordinates, one load and the block.

        Args:
            width: Number of local coordinates.

        Returns:
            Number of doubles needed in device memory per world.
        """
        total = width + (4 if self.is_planar else 7)
        return 0 if width <= self.shared_width else total * (total + 1) // 2


_WARP_WIDTH = wp.constant(EliminationConfig.block_dim)


@wp.func
def world_and_lane(thread: int, groups: int) -> tuple[int, int]:
    """Decode interleaved worlds within one branch.

    Args:
        thread: Local thread index along the padded branch.
        groups: Number of independent worlds per CUDA warp.

    Returns:
        World index and cooperating lane within that world.
    """
    return (
        thread // _WARP_WIDTH * groups + thread % groups,
        thread % _WARP_WIDTH // groups,
    )


FUSED = EliminationConfig(1, 0)
# One warp owns the local triangle and the child boundary at every width.
# The shared storage capacity affects only the placement of the triangle.
COOPERATIVE = EliminationConfig(32, 36)

_CUDA_SOURCE = Path(__file__).with_suffix(".cuh").read_text(encoding="utf-8")


# Keep the host check and the native stride expressions in one place. These
# names are relative to the tree descriptor, including optional empty views.
_CONTIGUOUS_VECTORS = (
    "sites.ranges",
    "sites.scratch_offsets",
    "sites.elimination_offsets",
    "dynamics.active_site_indices",
    "dynamics.site_stiffness_ranges",
    "dynamics.material_correction_rows",
)
_CONTIGUOUS_MATRICES = (
    "operands",
    "result",
    "block_status",
    "sites.inertia",
    "sites.inertia_triangle",
    "sites.wrench",
    "sites.momentum",
    "sites.passive_force",
    "sites.effort",
    "sites.elimination_scratch",
    "dynamics.material_inertia_corrections",
    "dynamics.terms",
    "factors.elimination_blocks",
    "factors.block_sources",
    "factors.articulated_inertia",
    "factors.boundary_vectors",
    "factors.inertia_coupling_columns",
)


def has_packed_strides(row: Any) -> bool:
    """Check the strides used by the packed CUDA elimination function.

    Args:
        row: Bound tree descriptor of a connected cooperative layout.

    Returns:
        Whether all addressed arrays have the expected storage order.
    """
    for name in _CONTIGUOUS_VECTORS + _CONTIGUOUS_MATRICES:
        owner, _, field = name.rpartition(".")
        view = getattr(getattr(row, owner) if owner else row, field)
        if view is not None and view.size and not view.is_contiguous:
            return False
    for view in (row.factors.local_ldl_factors, row.motion.motion_columns):
        if (
            view is not None
            and view.size
            and not view.transpose((1, 2, 0)).is_contiguous
        ):
            return False
    return True


def _packed_views() -> str:
    """Load only the views used by one block and derive their verified strides.

    Returns:
        Native prologue for the packed cooperative kernel.
    """
    return (
        """
#ifdef __CUDA_ARCH__
auto row = wp::index(rows, index);
auto vector_stride = [](auto& field) {
    field.strides[0] = sizeof(*field.data);
};
auto matrix_strides = [](auto& field) {
    field.strides[1] = sizeof(*field.data);
    field.strides[0] = field.strides[1] * field.shape[1];
};
"""
        + "".join(f"vector_stride(row.{field});\n" for field in _CONTIGUOUS_VECTORS)
        + "".join(f"matrix_strides(row.{field});\n" for field in _CONTIGUOUS_MATRICES)
        + """
auto world_first = [](auto& field) {
    field.strides[0] = sizeof(*field.data);
    field.strides[2] = field.strides[0] * field.shape[0];
    field.strides[1] = field.strides[2] * field.shape[2];
};
world_first(row.factors.local_ldl_factors);
if constexpr (boundary_width == 6)
    world_first(row.motion.motion_columns);
const auto& packed_params = row.operands;
const int configuration_offset = row.configuration_offset;
const int num_dofs = row.num_dofs;
const auto& motion = row.motion;
const auto& dynamics = row.dynamics;
auto& factors = row.factors;
const auto& sites = row.sites;
auto result = row.result;
auto block_status_codes = row.block_status;
#endif
"""
    )


def make_block_elimination_cuda(
    elimination_config: EliminationConfig, *, packed_type: type | None = None
) -> wp.Function:
    """Bind one group size independently of the GVS order or batch size.

    Args:
        elimination_config: Cooperative launch configuration for this kernel.
        packed_type: Tree descriptor with verified storage, or None for general strides.

    Returns:
        Native function accepting the same factors as the fused inward pass.

    Raises:
        ValueError: Scalar elimination must leave its root load for recovery.
    """
    if elimination_config.threads_per_group <= 1:
        raise ValueError("Native root substitution requires a cooperative group")
    factor_type = (
        PlanarRecursiveFactors
        if elimination_config.is_planar
        else SpatialRecursiveFactors
    )
    site_type = (
        PlanarBlockSiteContributions
        if elimination_config.is_planar
        else SpatialBlockSiteContributions
    )
    constants = (
        f"constexpr int boundary_width = {3 if elimination_config.is_planar else 6};\n"
        f"constexpr int group_size = {elimination_config.threads_per_group};\n"
        f"constexpr int shared_width = {elimination_config.shared_width};\n"
        f"constexpr int groups = {elimination_config.groups};\n"
        f"constexpr int invalid_code = {int(StatusCode.INVALID_INPUT)};\n"
        f"constexpr int singular = {int(StatusCode.SINGULAR)};\n"
    )

    if packed_type is not None:

        @wp.func_native(constants + _packed_views() + _CUDA_SOURCE)
        def eliminate_packed_block_cuda(
            rows: wp.array[packed_type],
            index: int,
            world: int,
            block: int,
            lane: int,
        ) -> None:
            """Load the current descriptor only for the duration of this block.

            Args:
                rows: Bound workspaces in the same boundary dimension.
                index: Layout index in the descriptor table.
                world: Local world index.
                block: Coordinate block to condense.
                lane: Thread within the cooperative group.

            Returns:
                None. Publish reduced terms and per-block status.
            """
            ...

        return eliminate_packed_block_cuda

    @wp.func_native(constants + _CUDA_SOURCE)
    def eliminate_projected_block_cuda(
        packed_params: wp.array2d[wp.float64],
        configuration_offset: int,
        num_dofs: int,
        motion: MotionWorkspace,
        dynamics: DynamicsWorkspace,
        factors: factor_type,
        sites: site_type,
        world: int,
        block: int,
        lane: int,
        result: wp.array2d[wp.float64],
        block_status_codes: wp.array2d[int],
    ) -> None:
        """Assemble one projected block and condense it onto its parent.

        Args:
            packed_params: Packed physical inputs and applied loads.
            configuration_offset: Velocity-aligned configuration start.
            num_dofs: Velocity width.
            motion: Local motion columns at child boundaries.
            dynamics: Local impedance, armature and material terms.
            factors: Schedule and retained factors for subsequent solves.
            sites: Projected loads, inertia and overflow storage.
            world: Local world index.
            block: Coordinate block in the elimination schedule.
            lane: Thread index within the cooperating group.
            result: Reduced generalized efforts.
            block_status_codes: Per-block diagnostics consumed by parents.

        Returns:
            None. Publish the factors and status before advancing the branch.
        """
        ...

    return eliminate_projected_block_cuda


@wp.func_native("""
#ifdef __CUDA_ARCH__
const int group = threadIdx.x % groups;
const unsigned mask = (0xffffffffu / ((1u << groups) - 1u)) << group;
__syncwarp(mask);
#endif
""")
def sync_recovery_cuda(groups: int) -> None:
    """Synchronize interleaved lanes assigned to one world.

    Args:
        groups: Concurrent worlds in this CUDA warp.

    Returns:
        None. Make the parent acceleration and status available to all rows.
    """
    ...


@wp.func_native("""
#ifdef __CUDA_ARCH__
const int group = threadIdx.x % groups;
const unsigned mask = (0xffffffffu / ((1u << groups) - 1u)) << group;
const int lanes = 32 / groups;
__syncwarp(mask);
// Each lane keeps one row in a register. Earlier panels are already
// complete in global memory. Broadcast each pivot in coordinate order.
for (int start = first; start < stop; start += lanes) {
    const int row = start + lane;
    double rhs = 0.0;
    if (row < stop) {
        rhs = wp::index(result, world, row);
        for (int k = first; k < start; ++k)
            rhs -= wp::index(factors, world, row, k-first) * wp::index(result, world, k);
    }
    for (int k = start; k < stop && k < start + lanes; ++k) {
        if (row == k)
            rhs /= wp::index(factors, world, row, row-first);
        const double x = __shfl_sync(mask, rhs, group + (k-start)*groups);
        if (row > k && row < stop)
            rhs -= wp::index(factors, world, row, k-first) * x;
    }
    if (row < stop)
        wp::index(result, world, row) = rhs;
    if (__any_sync(mask, !isfinite(rhs)) && lane == 0)
        wp::index(status, block, world) = invalid_code;
    __syncwarp(mask);
}
#endif
""")
def substitute_child_cuda(
    factors: wp.array3d[wp.float64],
    result: wp.array2d[wp.float64],
    status: wp.array2d[int],
    world: int,
    block: int,
    first: int,
    stop: int,
    lane: int,
    groups: int,
    invalid_code: int,
) -> None:
    """Solve a child block cooperatively after subtracting the boundary term.

    Args:
        factors: Retained reverse LDL factors.
        result: Reduced loads overwritten by accelerations.
        status: Diagnostic codes by block and world.
        world: Local world index.
        block: Child block index.
        first: First velocity coordinate.
        stop: Exclusive upper coordinate index.
        lane: Lane within this world's group.
        groups: Number of interleaved worlds per CUDA warp.
        invalid_code: Status to publish for nonfinite results.

    Returns:
        None. Finish every panel before the next one reads its coordinates.
    """
    ...
