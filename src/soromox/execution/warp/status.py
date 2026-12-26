"""Sticky first-failure buffers for native Warp operations."""

from typing import Any

import warp as wp

from ..status import Status


@wp.kernel
def _record(
    inputs: wp.array[wp.int32],
    operation: int,
    field: int,
    step: int,
    time: wp.float64,
    codes: wp.array[wp.int32],
    ops: wp.array[wp.int32],
    fields: wp.array[wp.int32],
    steps: wp.array[wp.int32],
    times: wp.array[wp.float64],
):
    """Record new failures without overwriting earlier ones."""
    i = wp.tid()
    if codes[i] == 0 and inputs[i] != 0:
        codes[i] = inputs[i]
        ops[i] = operation
        fields[i] = field
        steps[i] = step
        times[i] = time


@wp.kernel
def _commit(
    codes: wp.array[wp.int32], source: wp.array2d[Any], target: wp.array2d[Any]
):
    """Commit only rows whose entire update succeeded."""
    i, j = wp.tid()
    if codes[i] == 0:
        target[i, j] = source[i, j]


class WarpStatus(Status):
    """Reusable diagnostics with one row per runtime world."""

    def clear(self) -> None:
        """Reset all failures and mark step and time as unavailable."""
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
        wp.launch(
            _record,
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
                _commit,
                dim=source.shape,
                inputs=[self.code, source],
                outputs=[target],
                device=target.device,
            )


def allocate(count: int, device: Any) -> WarpStatus:
    """Create status storage in global order.

    Args:
        count: Number of worlds.
        device: Warp device.

    Returns:
        Cleared status.
    """
    status = WarpStatus(
        wp.array(list(range(count)), dtype=wp.int32, device=device),
        wp.empty(count, dtype=wp.int32, device=device),
        wp.empty(count, dtype=wp.int32, device=device),
        wp.empty(count, dtype=wp.int32, device=device),
        wp.empty(count, dtype=wp.int32, device=device),
        wp.empty(count, dtype=wp.float64, device=device),
    )
    status.clear()
    return status
