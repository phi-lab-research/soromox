"""Independent closure equations below fixed attachments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import warp as wp

from ....model import Closure, Model
from ...constraints import width
from ..scheduling import commands as submit
from ..scheduling.cuda.streams import current_stream

if TYPE_CHECKING:
    from ...runtime import ModelRuntime


def identify_independent_blocks(
    model: Model, owners: tuple
) -> tuple[tuple[int, ...], ...]:
    """Group closure rows by the first moving ancestor of their endpoints.

    Depth first order makes each subtree's velocity interval contiguous.
    Both the position metric and physical inertia separate across subtrees
    rooted on fixed supports. A moving base joins all of its descendants.
    This partition does not apply to the implicit step operator.

    Args:
        model: One discretized tree.
        owners: Physical rows in declaration order.

    Returns:
        Row indices in subtree order for equal sized, fully covered blocks.
        An empty tuple requests the coupled solve.
    """
    if len(owners) < 2 or not all(isinstance(owner, Closure) for owner in owners):
        return ()
    ancestors: list[int | None] = []
    branches: dict[object, int | None] = {None: None}
    sizes: list[int] = []
    for link, joint in zip(model.link_layouts, model.joint_layouts, strict=True):
        parent = link.parent_index
        branch = ancestors[parent] if parent is not None else None
        size = link.v.stop - joint.v.start
        if branch is None and size:
            branch = len(sizes)
            sizes.append(0)
        if branch is not None:
            sizes[branch] += size
        ancestors.append(branch)
        branches[link.link] = branch
        branches[joint.joint] = branch
    if len(sizes) < 2 or len(set(sizes)) != 1:
        return ()

    rows: list[list[int]] = [[] for _ in sizes]
    start = 0
    for owner in owners:
        endpoints = (owner.first.owner, owner.second.owner)
        if any(endpoint not in branches for endpoint in endpoints):
            return ()
        moving = {branches[endpoint] for endpoint in endpoints} - {None}
        if len(moving) != 1:
            return ()
        branch = moving.pop()
        assert branch is not None
        end = start + width(owner)
        rows[branch].extend(range(start, end))
        start = end
    if len({len(block) for block in rows}) != 1:
        return ()
    return tuple(map(tuple, rows))


@wp.kernel(enable_backward=False)
def _pack_projection_kernel(
    rows: wp.array2d[int],
    jacobian: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    gap: wp.array2d[wp.float64],
    local_jacobian: wp.array3d[wp.float64],
    local_response: wp.array3d[wp.float64],
    local_gap: wp.array2d[wp.float64],
) -> None:
    """Gather diagonal submatrices without materializing the full row product.

    Args:
        rows: Physical row indices for each branch.
        jacobian: Full tangent rows.
        response: Inertia responses or the same storage as jacobian.
        gap: Position errors.
        local_jacobian: Independent tangent rows.
        local_response: Optional velocity response blocks.
        local_gap: Independent position errors.

    Returns:
        None. Pack consecutive blocks within each world.
    """
    index, i, j = wp.tid()
    branch = index % rows.shape[0]
    world = index // rows.shape[0]
    row = rows[branch, i]
    column = branch * local_jacobian.shape[2] + j
    local_jacobian[index, i, j] = jacobian[world, row, column]
    if local_response.shape[0] > 0:
        local_response[index, i, j] = response[world, row, column]
    if j == 0:
        local_gap[index, i] = gap[world, row]


@wp.kernel(enable_backward=False)
def _merge_projection_status_kernel(
    codes: wp.array2d[int], result: wp.array[int]
) -> None:
    """Restore the first failed block in each world.

    Args:
        codes: Solver diagnostics by world and branch.
        result: One code per world.

    Returns:
        None. Write zero for success.
    """
    w = wp.tid()
    result[w] = 0
    for i in range(codes.shape[1]):
        if codes[w, i] != 0:
            result[w] = codes[w, i]
            break


@dataclass(frozen=True)
class ProjectionBlocks:
    """Map physical rows to independent blocks in velocity order.

    Args:
        rows: Device indices of shape (branches, rows per branch).
    """

    rows: wp.array

    def pack(
        self, jacobian: wp.array, response: wp.array, gap: wp.array
    ) -> tuple[wp.array, wp.array, wp.array]:
        """Pack the Jacobian, response and position error for each branch.

        Args:
            jacobian: Physical tangent rows.
            response: Transposed response columns.
            gap: Position errors in physical order.

        Returns:
            Compact arrays with a combined world and branch axis.
        """
        count, width = self.rows.shape
        worlds = jacobian.shape[0] * count
        local_jacobian = wp.empty(
            (worlds, width, jacobian.shape[2] // count),
            dtype=jacobian.dtype,
            device=jacobian.device,
        )
        local_response = None if response is jacobian else wp.empty_like(local_jacobian)
        local_gap = wp.empty((worlds, width), dtype=gap.dtype, device=gap.device)
        submit.launch(
            _pack_projection_kernel,
            local_jacobian.shape,
            inputs=[self.rows, jacobian, response, gap],
            outputs=[local_jacobian, local_response, local_gap],
            device=jacobian.device,
        )
        return (
            local_jacobian,
            local_jacobian if local_response is None else local_response,
            local_gap,
        )

    def merge_codes(self, codes: wp.array) -> wp.array:
        """Reduce block failures without synchronizing the host.

        Args:
            codes: Flattened per-block status codes.

        Returns:
            Per-world solver status codes.
        """
        count = self.rows.shape[0]
        worlds = codes.size // count
        result = wp.empty(worlds, dtype=int, device=codes.device)
        submit.launch(
            _merge_projection_status_kernel,
            worlds,
            inputs=[codes.reshape((worlds, count))],
            outputs=[result],
            device=codes.device,
        )
        return result


def projection_blocks(runtime: ModelRuntime, owners: tuple) -> ProjectionBlocks | None:
    """Reuse the row map for successive projections on the same stream.

    Args:
        runtime: Local runtime for one mechanism.
        owners: Ordered constraint declarations.

    Returns:
        A compact row map when the model separates, otherwise None.
    """
    # Threaded CPU execution already partitions worlds. Serial packing
    # would introduce an extra barrier between those worker ranges.
    if runtime._cpu_pool is not None or len(owners) < 2:
        return None
    local = runtime._workspaces
    if not hasattr(local, "projection_blocks"):
        local.projection_blocks = {}
    model = runtime.models[0]
    key = (model, current_stream(runtime.device))
    if key not in local.projection_blocks:
        rows = identify_independent_blocks(model, owners)
        local.projection_blocks[key] = (
            ProjectionBlocks(wp.array(rows, dtype=int, device=runtime.device))
            if rows
            else None
        )
    return local.projection_blocks[key]
