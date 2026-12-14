"""Reusable Warp commands for batches with one descriptor per model."""

import warp as wp


def descriptor(dtype, **fields):
    """Bind a kernel descriptor by field name.

    Args:
        dtype: Warp struct type for one rod.
        **fields: Arrays and nested descriptors for this stage.

    Returns:
        Populated Warp struct retaining its array views.
    """
    result = dtype()
    for name in dtype.vars:
        setattr(result, name, fields[name])
    return result


class PackedLaunches:
    """Retain work tables, launch commands and captured arrays across evaluations."""

    def __init__(self, device):
        """Initialize a sequence of forward kernels.

        Args:
            device: Warp device for all descriptors and commands.

        Returns:
            None. The sequence is initially empty.
        """
        self.device = device
        self.binding = None
        self.captured = []
        self.commands = []
        self.storage = []

    def _table(self, rows, dtype):
        """Upload a table and retain all referenced owners.

        Args:
            rows: Per-rod descriptors or integer work items.
            dtype: Element type of the device table.

        Returns:
            Contiguous array for a prepared launch command.
        """
        table = wp.array(rows, dtype=dtype, device=self.device)
        self.storage.extend((rows, table))
        return table

    def _stage(self, kernel, descriptors, work, *, lanes=1, block=None, extra=()):
        """Record a kernel invocation without executing it.

        Args:
            kernel: Packed Warp kernel.
            descriptors: Device table of per-rod operands.
            work: Rod and local index triples.
            lanes: Threads per work item, or None for a tiled launch.
            block: CUDA block size for tiled or cooperative kernels.
            extra: Additional arrays such as root variants.

        Returns:
            None. Appends a reusable command for nonempty work.
        """
        if not work:
            return
        items = self._table(work, wp.vec3i)
        dim = (
            len(work) if lanes == 1 else (len(work), block if lanes is None else lanes)
        )
        self.commands.append(
            wp.launch(
                kernel,
                dim=dim,
                inputs=[descriptors, items, *extra],
                block_dim=block or (256 if self.device.is_cuda else 1),
                device=self.device,
                record_cmd=True,
            )
        )

    def launch(self):
        """Launch the bound commands in order.

        Returns:
            None. Writes all rods on the current device stream.
        """
        # Captured graphs reference raw device pointers even after a later rebind.
        if (
            self.device.is_cuda
            and self.device.is_capturing
            and (not self.captured or self.captured[-1] is not self.storage)
        ):
            self.captured.append(self.storage)
        for command in self.commands:
            command.launch()
