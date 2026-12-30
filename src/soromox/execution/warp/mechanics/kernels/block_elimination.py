"""Bind the cooperative CUDA factorization to Warp's recursive workspaces."""

from pathlib import Path

import warp as wp

from ....status import StatusCode
from ..assembly import DynamicsWorkspace
from ..kinematics import MotionWorkspace
from ..recursive import BlockSiteContributions, RecursiveFactors

# One CUDA warp per thread block. Limit shared storage to support multiple
# resident blocks. Wider systems use the same algorithm in device memory.
SHARED_BLOCK_CAPACITIES = {4: 8, 16: 16, 32: 36}
_CUDA_SOURCE = Path(__file__).with_suffix(".cuh").read_text(encoding="utf-8")


def make_block_elimination_cuda(threads_per_group: int) -> wp.Function:
    """Bind one group size independently of the GVS order or batch size.

    Args:
        threads_per_group: Cooperating threads for one world and branch.

    Returns:
        Native function accepting the same factors as the fused inward pass.
    """
    constants = (
        f"constexpr int group_size = {threads_per_group};\n"
        f"constexpr int shared_width = {SHARED_BLOCK_CAPACITIES[threads_per_group]};\n"
        f"constexpr int singular = {int(StatusCode.SINGULAR)};\n"
    )

    @wp.func_native(constants + _CUDA_SOURCE)
    def eliminate_projected_block_cuda(
        packed_params: wp.array2d[wp.float64],
        configuration_offset: int,
        num_dofs: int,
        motion: MotionWorkspace,
        dynamics: DynamicsWorkspace,
        factors: RecursiveFactors,
        sites: BlockSiteContributions,
        world: int,
        block: int,
        lane: int,
        result: wp.array2d[wp.float64],
        code: int,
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
            code: Input or child failure inherited by this block.
            block_status_codes: Per-block diagnostics consumed by parents.

        Returns:
            None. Publish the factors and status before advancing the branch.
        """
        ...

    return eliminate_projected_block_cuda
