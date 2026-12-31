"""Sticky first-failure buffers for native Warp operations."""

from typing import Any

import warp as wp

from ..status import Status
from .scheduling import commands as submit


@wp.kernel
def _record_kernel(
    input_codes: wp.array[wp.int32],
    operation_id: int,
    field_id: int,
    step: int,
    time: wp.float64,
    status_codes: wp.array[wp.int32],
    operation_ids: wp.array[wp.int32],
    field_ids: wp.array[wp.int32],
    steps: wp.array[wp.int32],
    times: wp.array[wp.float64],
) -> None:
    """Record new failures without overwriting earlier ones.

    Args:
        input_codes: Codes for the current query in global world order.
        operation_id: Numeric query identifier.
        field_id: Numeric input identifier or -1.
        step: Integration step or -1.
        time: Time in seconds or NaN.
        status_codes: First failure code per world.
        operation_ids: Query responsible for each failure.
        field_ids: Input responsible for each failure.
        steps: Step of each failure.
        times: Time of each failure in seconds.

    Returns:
        None. Update the diagnostic arrays in place.
    """
    world_id = wp.tid()
    if status_codes[world_id] == 0 and input_codes[world_id] != 0:
        status_codes[world_id] = input_codes[world_id]
        operation_ids[world_id] = operation_id
        field_ids[world_id] = field_id
        steps[world_id] = step
        times[world_id] = time


@wp.kernel
def _commit_kernel(
    status_codes: wp.array[wp.int32], source: wp.array2d[Any], target: wp.array2d[Any]
) -> None:
    """Commit only rows whose entire update succeeded.

    Args:
        status_codes: First failure code per world.
        source: Proposed state in world order.
        target: State to update in successful worlds.

    Returns:
        None. Preserve the previous state of failed worlds.
    """
    world_id, j = wp.tid()
    if status_codes[world_id] == 0:
        target[world_id, j] = source[world_id, j]


class WarpStatus(Status):
    """Reusable diagnostics with one row per runtime world."""

    def clear(self) -> None:
        """Reset all failures and mark step and time as unavailable."""
        if hasattr(self, "_counts"):
            self._counts.zero_()
        self.code.zero_()
        self.operation.zero_()
        self.field.fill_(-1)
        self.step.fill_(-1)
        self.time.fill_(float("nan"))

    def record(
        self,
        codes: wp.array,
        operation: int,
        field: int = -1,
        step: int = -1,
        time: float = float("nan"),
    ) -> None:
        """Accumulate the first failure of each world.

        Args:
            codes: One int32 code per world.
            operation: Query ID.
            field: Field ID.
            step: Integration index if applicable.
            time: Time in seconds if applicable.
        """
        if (
            codes.device != self.code.device
            or codes.shape != self.code.shape
            or codes.dtype != wp.int32
        ):
            raise ValueError("Incompatible status input")
        submit.launch(
            _record_kernel,
            dim=codes.size,
            inputs=[codes, operation, field, step, wp.float64(time)],
            outputs=[self.code, self.operation, self.field, self.step, self.time],
            device=codes.device,
        )

    def commit(self, source: wp.array, target: wp.array) -> None:
        """Copy successful world rows to a state field.

        Args:
            source: Proposed state matrix.
            target: Writable matrix retaining prior rows on failure.
        """
        if (
            source.shape != target.shape
            or source.ndim != 2
            or source.shape[0] != self.code.size
            or source.dtype != target.dtype
            or source.device != target.device
            or source.device != self.code.device
        ):
            raise ValueError("Incompatible state buffers")
        if source.size:
            wp.launch(
                _commit_kernel,
                dim=source.shape,
                inputs=[self.code, source],
                outputs=[target],
                device=target.device,
            )


def allocate(
    num_worlds: int, device: Any, *, world_ids: tuple[int, ...] | None = None
) -> WarpStatus:
    """Create status storage in global order.

    Args:
        num_worlds: Number of worlds.
        device: Warp device.
        world_ids: Original world IDs when recording a subset of a batch.

    Returns:
        Cleared status.
    """
    status = WarpStatus(
        wp.array(
            world_ids if world_ids is not None else list(range(num_worlds)),
            dtype=wp.int32,
            device=device,
        ),
        wp.empty(num_worlds, dtype=wp.int32, device=device),
        wp.empty(num_worlds, dtype=wp.int32, device=device),
        wp.empty(num_worlds, dtype=wp.int32, device=device),
        wp.empty(num_worlds, dtype=wp.int32, device=device),
        wp.empty(num_worlds, dtype=wp.float64, device=device),
    )
    status.clear()
    return status


def merge_status(first: WarpStatus, second: WarpStatus) -> WarpStatus:
    """Append mechanical failures to actuator diagnostics.

    Args:
        first: Projection diagnostics.
        second: Solve diagnostics.

    Returns:
        Updated status in world order.
    """
    first.record(second.code, 7)
    return first
