"""Bind the cooperative CUDA factorization to Warp's recursive workspaces."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import warp as wp

from .....status import StatusCode
from ...assembly import DynamicsWorkspace
from ...kinematics import MotionWorkspace
from ...recursive import BlockSiteContributions, RecursiveFactors


# One CUDA warp per thread block. Limit shared storage to support multiple
# resident blocks. Wider systems use the same algorithm in device memory.
@dataclass(frozen=True)
class EliminationConfig:
    """Describe one CUDA kernel and its storage requirements.

    Attributes:
        threads_per_group: Threads per world on the same branch.
        shared_width: Maximum number of local coordinates in shared memory.
        block_dim: One hardware warp per block for the synchronization mask.
    """

    threads_per_group: int
    shared_width: int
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
        return (num_worlds + self.groups - 1) // self.groups * self.block_dim

    def scratch_size(self, width: int) -> int:
        """Reserve overflow for six spatial coordinates, one load and the block.

        Args:
            width: Number of local coordinates.

        Returns:
            Number of doubles needed in device memory per world.
        """
        return 0 if width <= self.shared_width else (width + 7) * (width + 8) // 2


FUSED = EliminationConfig(1, 0)
COOPERATIVE = (
    EliminationConfig(4, 8),
    EliminationConfig(16, 16),
    EliminationConfig(32, 36),
)

_CUDA_SOURCE = Path(__file__).with_suffix(".cuh").read_text(encoding="utf-8")


def make_block_elimination_cuda(elimination_config: EliminationConfig) -> wp.Function:
    """Bind one group size independently of the GVS order or batch size.

    Args:
        elimination_config: Cooperative launch configuration for this kernel.

    Returns:
        Native function accepting the same factors as the fused inward pass.
    """
    constants = (
        f"constexpr int group_size = {elimination_config.threads_per_group};\n"
        f"constexpr int shared_width = {elimination_config.shared_width};\n"
        f"constexpr int groups = {elimination_config.groups};\n"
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
