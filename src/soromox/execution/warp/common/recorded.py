"""Packed launches and owned storage for native Warp reverse-mode execution.

Descriptors point to Warp arrays and their gradients. Registering the owners
with the Tape keeps the arrays alive and lets the Tape clear their gradients.
"""

import math
from concurrent.futures import wait
from functools import cache
from typing import NamedTuple

import numpy as np
import warp as wp


class RecordedArena:
    """Allocate packed primal storage with optional adjoints and disjoint shaped views."""

    def __init__(self, size, *, device, requires_grad=True):
        """Allocate FP64 workspace and an optional zero-initialized gradient buffer.

        Args:
            size (int): Total number of scalar entries reserved for this evaluation.
            device (str | wp.Device): Warp device or device alias owning the allocation.
            requires_grad (bool): Allocate an adjoint buffer; False creates primal-only storage.

        Returns:
            result (None): Initializes the allocation and its next-free offset.
        """
        self.values = wp.empty(
            size, dtype=wp.float64, device=device, requires_grad=requires_grad
        )
        self.offset = 0

    def empty(self, shape):
        """Reserve a disjoint shaped view into the workspace.

        Args:
            shape (tuple[int, ...]): Contiguous output dimensions; their product consumes arena entries.

        Returns:
            result (wp.array): FP64 Warp array view referencing its owner and optional matching
                gradient view. Primal entries are uninitialized.

        Raises:
            ValueError: If the requested view exceeds the remaining allocation.
        """
        size = math.prod(shape)
        end = self.offset + size
        if end > self.values.size:
            raise ValueError("Recorded workspace layout exceeds its allocation")

        result = self.view(self.offset, shape)
        self.offset = end
        return result

    def allocate_rows(self, shapes, *, dense_fields=()):
        """Reserve named buffers for each row of a recorded batch.

        Args:
            shapes: Ordered mappings of field names to per-row shapes.
            dense_fields: Fields to store contiguously across rows. Each
                must have the same shape with a leading dimension of one.

        Returns:
            A buffer mapping per row and the dense view layout, if requested.
        """
        rows = [{} for _ in shapes]
        offsets, dimensions = [], []
        for name in dense_fields:
            shape = shapes[0][name]
            if shape[0] != 1 or any(row[name] != shape for row in shapes):
                raise ValueError("Dense fields require identical one-row shapes")
            offsets.append(self.offset)
            dimensions.append((len(rows), *shape[1:]))
            for row in rows:
                row[name] = self.empty(shape)
        for row, fields in zip(rows, shapes, strict=True):
            for name, shape in fields.items():
                if name not in row:
                    row[name] = self.empty(shape)
        views = (
            RecordedViews(offsets, dimensions, device=self.values.device)
            if dense_fields
            else None
        )
        return rows, views

    def view(self, offset, shape):
        """Return a view of an existing region in the workspace.

        Args:
            offset (int): FP64 element offset within this arena.
            shape (tuple[int, ...]): Contiguous dimensions of the requested region.

        Returns:
            result (wp.array): Primal view with optional matching gradients and owning references.

        Raises:
            ValueError: If the requested region falls outside the allocation.
        """
        return recorded_view(self.values, offset, shape)


def recorded_view(values, offset, shape):
    """Return a view of contiguous FP64 values and their gradients.

    Args:
        values (wp.array): Contiguous FP64 owner or view, with optional gradients.
        offset (int): Scalar offset relative to values.
        shape (tuple[int, ...]): Nonnegative dimensions of the requested region.

    Returns:
        result (wp.array): Non-owning shaped view referencing values and its gradient buffer.

    Raises:
        ValueError: If the array is not contiguous FP64 or the region is out of bounds.
    """
    if values.dtype != wp.float64 or not values.is_contiguous:
        raise ValueError("Recorded views require contiguous FP64 storage")
    if (
        offset < 0
        or any(n < 0 for n in shape)
        or offset + math.prod(shape) > values.size
    ):
        raise ValueError("Recorded workspace view exceeds its allocation")
    gradient = None
    if values.grad is not None:
        gradient = wp.array(
            ptr=values.grad.ptr + offset * 8 if values.grad.ptr else None,
            dtype=wp.float64,
            shape=shape,
            device=values.device,
            pinned=values.grad.pinned,
        )
        gradient._ref = values.grad
    result = wp.array(
        ptr=values.ptr + offset * 8 if values.ptr else None,
        dtype=wp.float64,
        shape=shape,
        device=values.device,
        pinned=values.pinned,
        grad=gradient,
    )
    result._ref = values
    return result


class _ViewTemplate(NamedTuple):
    """Share native initialization state and a compiled array contract.

    Attributes:
        array_state: Unexposed Warp array initialization dictionary, copied per view.
        contract: Immutable shape, strides and precision shared by buffer references.
    """

    array_state: dict
    contract: tuple


class RecordedViews:
    """Prepare reusable metadata for FP64 views of different shapes.

    Materialized bindings are Warp arrays with independent Python/ctypes/interface
    state and owning references. Only immutable initialization metadata is reused;
    each binding can coexist with older recordings and different gradient buffers.
    """

    def __init__(self, offsets, shapes, *, device):
        """Validate offsets/shapes and prepare non-owning metadata templates.

        Args:
            offsets (Sequence[int]): Nonnegative scalar offsets within the future owner.
            shapes (Sequence[tuple[int, ...]]): Contiguous dimensions, one per offset;
                dimensions and view lengths may differ between instances.
            device (str | wp.Device): Device of all owners accepted by this layout.

        Returns:
            result (None): Stores the view metadata and the minimum allocation size.

        Raises:
            ValueError: If offsets are negative or sequence lengths differ.
        """
        self.device = wp.get_device(device)
        self.entries = []
        self.size = 0
        templates = {}
        for offset, shape in zip(offsets, shapes, strict=True):
            if offset < 0:
                raise ValueError("Recorded view offsets must be nonnegative")
            shape = tuple(shape)
            if shape not in templates:
                # A never-used, non-owning array supplies Warp's complete initial
                # state. It has no deleter, owner, gradient or cached interfaces.
                template = wp.array(
                    ptr=0, dtype=wp.float64, shape=shape, device=self.device
                )
                templates[shape] = _ViewTemplate(
                    template.__dict__.copy(),
                    (template.shape, template.strides, template.dtype),
                )
            self.entries.append((int(offset), templates[shape]))
            self.size = max(self.size, int(offset) + math.prod(shape))

    @staticmethod
    def _view(metadata, owner, offset, gradient=None):
        """Create a view of an existing allocation from a validated template.

        Args:
            metadata (_ViewTemplate): Shared native initialization state and array contract.
            owner (wp.array): Contiguous FP64 primal or gradient storage on the layout device.
            offset (int): Validated scalar offset into owner.
            gradient (wp.array | None): Matching adjoint owner to bind with the primal view.

        Returns:
            result (wp.array): Native non-owning view with fresh metadata and a strong owner reference.
        """
        # Copy the initial state of a fresh Warp array. Each view needs its
        # own cached interfaces, access flags and deleter.
        result = object.__new__(wp.array)
        result.__dict__ = metadata.array_state.copy()
        result.ptr = owner.ptr + offset * 8 if owner.ptr else 0
        result._ref = owner
        if gradient is not None:
            result._grad = RecordedViews._view(metadata, gradient, offset)
            result._requires_grad = True
        return result

    def bind(self, values, *, references=False):
        """Create independent native views for the current primal/gradient allocation.

        Args:
            values (wp.array): Contiguous FP64 storage on the layout device, large
                enough for all views. Its current gradient buffer is bound by reference.
            references (bool): Return lightweight bindings for another packed stage.

        Returns:
            result (list[wp.array | RecordedArray]): Native views or buffer references
                in layout order. Each keeps the values and selected gradient buffer alive.

        Raises:
            ValueError: If precision, contiguity, device or capacity does not match.
        """
        if (
            values.dtype != wp.float64
            or not values.is_contiguous
            or values.device != self.device
            or values.size < self.size
        ):
            raise ValueError(
                "Recorded views require sufficient contiguous FP64 storage on the layout device"
            )
        gradient = values.grad
        # Pinned CPU storage has different memory-kind metadata. Keep its less
        # common construction path in Warp's public constructor.
        if values.pinned or (gradient is not None and gradient.pinned):
            return [
                recorded_view(values, offset, metadata.contract[0])
                for offset, metadata in self.entries
            ]
        if references:
            return [
                RecordedArray(values, gradient, offset, metadata)
                for offset, metadata in self.entries
            ]
        return [
            self._view(metadata, values, offset, gradient)
            for offset, metadata in self.entries
        ]

    def view(self, values, index):
        """Create a Warp view for the output at the requested index.

        Args:
            values: Contiguous FP64 allocation supplying primal and optional adjoint storage.
            index: Zero-based entry in this layout's compiled output views.

        Returns:
            A Warp view that keeps the values and their current gradient buffer alive.

        Raises:
            ValueError: If the owning allocation violates the compiled contract.
            IndexError: If the output index is outside the layout.
        """
        if (
            values.dtype != wp.float64
            or not values.is_contiguous
            or values.device != self.device
            or values.size < self.size
        ):
            raise ValueError(
                "Recorded views require sufficient contiguous FP64 storage on the layout device"
            )
        offset, metadata = self.entries[index]
        gradient = values.grad
        if values.pinned or (gradient is not None and gradient.pinned):
            return recorded_view(values, offset, metadata.contract[0])
        return self._view(metadata, values, offset, gradient)

    def reference(self, values, index):
        """Bind one output for use by the next packed stage.

        Args:
            values: Contiguous FP64 owner of this recording's primal/adjoint workspace.
            index: Output entry in this compiled view layout.

        Returns:
            Lightweight RecordedArray binding, or a native view for pinned storage.

        Raises:
            ValueError: If the owner violates this layout's allocation contract.
            IndexError: If index is outside the compiled outputs.
        """
        if (
            values.dtype != wp.float64
            or not values.is_contiguous
            or values.device != self.device
            or values.size < self.size
        ):
            raise ValueError(
                "Recorded views require sufficient contiguous FP64 storage on the layout device"
            )
        gradient = values.grad
        if values.pinned or (gradient is not None and gradient.pinned):
            return self.view(values, index)
        offset, metadata = self.entries[index]
        return RecordedArray(values, gradient, offset, metadata)


class RecordedArray:
    """Describe an FP64 array shared by consecutive Warp kernels.

    The binding stores references to the values and their current gradients.
    Call array() to access them as a Warp view.
    """

    __slots__ = ("owner", "gradient", "offset", "metadata", "contract")

    def __init__(self, owner, gradient, offset, metadata):
        """Capture validated storage and compiled metadata from RecordedViews.

        Args:
            owner: Contiguous FP64 primal allocation for this recording.
            gradient: Reference to the gradient buffer, if present.
            offset: Scalar offset into the primal and adjoint allocations.
            metadata (_ViewTemplate): Shared native initialization state and array contract.

        Returns:
            None. Stores references to both allocations.
        """
        self.owner, self.gradient, self.offset, self.metadata = (
            owner,
            gradient,
            offset,
            metadata,
        )
        self.contract = metadata.contract

    def array(self):
        """Expose this binding as an independent native Warp array view.

        Returns:
            FP64 view of the values and gradient buffer selected when the binding was created.
        """
        return RecordedViews._view(
            self.metadata, self.owner, self.offset, self.gradient
        )


def _upload_descriptors(table, dtype, device):
    """Upload a serialized table of Warp structs.

    Args:
        table (np.ndarray): Contiguous one-dimensional table with dtype's exact Warp ABI.
        dtype: Warp struct type describing each record.
        device (str | wp.Device): Destination device.

    Returns:
        result (wp.array): Struct array that keeps the host table alive. On the CPU,
            the array points directly to the table.
    """
    if not table.flags.writeable:
        table = table.copy()
    host = wp.array(ptr=table.ctypes.data, dtype=dtype, shape=table.shape, device="cpu")
    host._recorded_host = table
    device = wp.get_device(device)
    if device.is_cpu:
        return host
    result = wp.empty(table.shape, dtype=dtype, device=device)
    wp.copy(result, host)
    result._recorded_host = host
    return result


def recorded_placeholder(value):
    """Create an input placeholder that shares the original array storage.

    Args:
        value (wp.array | RecordedArray): Array or binding defining an input slot's contract.

    Returns:
        result (wp.array): Distinct non-owning placeholder referencing value and its gradients.
    """
    if isinstance(value, RecordedArray):
        value = value.array()
    result = wp.array(
        ptr=value.ptr,
        dtype=value.dtype,
        shape=value.shape,
        strides=value.strides,
        device=value.device,
        grad=value.grad,
    )
    result._ref = value
    return result


@cache
def _descriptor_dtype(descriptor):
    """Cache Warp's structured NumPy representation for descriptor uploads.

    Args:
        descriptor: Warp struct type defining the C field layout.

    Returns:
        result (np.dtype): Structured dtype with Warp's authoritative offsets and alignment.
    """
    return np.dtype(descriptor.numpy_dtype())


@wp.kernel(enable_backward=False)
def _zero_gradient_buckets(values: wp.fabricarray(dtype=wp.float64)):
    """Clear one FP64 element across independent native adjoint allocations.

    Args:
        values: Bucketed view of nonoverlapping gradient buffers.

    Returns:
        None. Clears every logical element without recording a derivative operation.
    """
    values[wp.tid()] = wp.float64(0.0)


class RecordedGradientGroup:
    """Clear independent native gradient allocations through one Warp bucketed view.

    The Tape uses one view to clear the original gradient buffers together.
    """

    def __init__(self, owners):
        """Register a fixed group of distinct, contiguous FP64 adjoint buffers.

        Args:
            owners: Nonempty independent primal owners with gradients on one device.

        Returns:
            None. Builds a native Warp fabricarray view over the original adjoint storage.

        Raises:
            ValueError: If gradients are missing, overlap, or differ in device/precision.
        """
        self.owners = tuple(dict.fromkeys(owners))
        if not self.owners:
            raise ValueError("Provide gradient owners")
        self.gradients = tuple(owner.grad for owner in self.owners)
        device = self.owners[0].device
        if any(
            g is None
            or g.dtype != wp.float64
            or not g.is_contiguous
            or g.device != device
            for g in self.gradients
        ):
            raise ValueError(
                "Gradient groups require contiguous FP64 adjoints on one device"
            )
        intervals = sorted(
            (g.ptr, g.ptr + g.size * 8) for g in self.gradients if g.size
        )
        if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("Grouped adjoint allocations must not overlap")
        self.values = wp.fabricarray(
            {
                "version": 1,
                "device": str(device),
                "attribs": {
                    "gradients": {
                        "type": (True, "f8", 1, 0, ""),
                        "access": 2,
                        "pointers": [g.ptr for g in self.gradients if g.size],
                        "counts": [g.size for g in self.gradients if g.size],
                    }
                },
            },
            attrib="gradients",
        )

    def zero_(self):
        """Clear every adjoint using one launch over the full logical length.

        Returns:
            None. Clears each gradient buffer in place.
        """
        if self.values.size:
            wp.launch(
                _zero_gradient_buckets,
                self.values.size,
                [self.values],
                device=self.values.device,
                record_tape=False,
            )

    def register(self):
        """Register this native view with the active Tape's gradient reset operation.

        Returns:
            None. Zero/reset clears each captured gradient in one native Warp operation.
            The Tape tracks other gradients individually.

        Raises:
            ValueError: If an owner now refers to a different adjoint allocation.
        """
        if any(
            owner.grad is not gradient
            for owner, gradient in zip(self.owners, self.gradients, strict=True)
        ):
            raise ValueError(
                "Rebuild the gradient group after replacing an owner's adjoint"
            )
        tape = wp._src.context.runtime.tape
        if tape is not None and self.values not in tape.gradients:
            # Warp 1.17 requires an exact fabricarray type for kernel arguments.
            # Keep the reset operation and allocation owners on the group.
            tape.gradients[self.values] = self
            grouped = getattr(tape, "_recorded_grouped_gradients", None)
            if grouped is None:
                grouped = {}
                tape._recorded_grouped_gradients = grouped
            grouped.update(zip(self.owners, self.gradients, strict=True))


def _register_owners(arrays):
    """Register array owners with the active Tape for native gradient reset.

    Args:
        arrays (Iterable[wp.array | RecordedArray]): Input, constant and workspace
            bindings, possibly overlapping views or operand references.

    Returns:
        result (None): Adds each gradient-owning allocation to the active Tape once.
    """
    tape = wp._src.context.runtime.tape
    if tape is not None:
        seen = set()
        grouped = getattr(tape, "_recorded_grouped_gradients", None)
        for value in arrays:
            if isinstance(value, RecordedArray):
                value = (
                    value.owner if value.owner.grad is value.gradient else value.array()
                )
            if value in seen or value in tape.gradients:
                continue
            gradient = value.grad
            if gradient is None:
                continue
            while value not in seen:
                seen.add(value)
                if value in tape.gradients:
                    break
                parent = value._ref
                parent_gradient = parent.grad if isinstance(parent, wp.array) else None
                # A replacement adjoint is independently owned even when its
                # primal remains a view of the original allocation.
                if parent_gradient is not None and (
                    gradient._ref is parent_gradient or gradient is parent_gradient
                ):
                    value, gradient = parent, parent_gradient
                    continue
                if grouped and grouped.get(value) is gradient:
                    break
                if value not in tape.gradients:
                    tape.get_adjoint(value)
                break


def recorded_descriptors(values, dtype, *, device):
    """Upload descriptors for each rod and keep their arrays alive.

    Warp uses embedded array gradient pointers for native differentiation. When a
    Tape is active, register owning arrays once so zero/reset clears gradients
    through shared and overlapping views. This does not install a custom adjoint.

    Args:
        values (Sequence): Sequence of initialized Warp struct instances, including nested
            structs.
        dtype (type): Warp struct type shared by all descriptors.
        device (str | wp.Device): Warp device or device alias receiving the descriptor array.

    Returns:
        result (wp.array): Warp struct array referencing the supplied structs and their
            referenced arrays.
    """
    values = tuple(values)
    table = np.frombuffer(
        b"".join(bytes(value.__ctype__()) for value in values),
        dtype=_descriptor_dtype(dtype),
    )
    result = _upload_descriptors(table, dtype, device)
    # Device descriptors contain pointers, not Python references. The launch's
    # descriptor array must keep all source views and constants alive as well.
    result._recorded_references = values
    tape = wp._src.context.runtime.tape
    if tape is not None:
        pending = list(values)
        arrays = []
        while pending:
            value = pending.pop()
            for name in value._cls.vars:
                field = getattr(value, name)
                if isinstance(field, wp.array):
                    arrays.append(field)
                elif hasattr(field, "_cls"):
                    pending.append(field)
        _register_owners(arrays)
    return result


class RecordedWork:
    """Compact per-world index ranges, without padding every world to the largest."""

    def __init__(self, counts, *, device):
        """Build compact index ranges for a heterogeneous launch.

        Args:
            counts (Sequence[int]): Nonnegative scalar work-item counts, one per rod in descriptor
                order.
            device (str | wp.Device): Warp device or alias owning the immutable work map.

        Returns:
            result (None): Stores (rod, start, end) ranges and the launch width.
        """
        counts = tuple(map(int, counts))
        self.width = max(1, min(128, max(counts, default=0)))
        entries = [
            (world, start, min(start + self.width, count))
            for world, count in enumerate(counts)
            for start in range(0, count, self.width)
        ]
        # Separate short ranges when the grid has too few blocks to fill the GPU.
        # Large batches already supply enough blocks and benefit from compact lanes.
        if 32 <= len(entries) <= 256 and wp.get_device(device).is_cuda:
            self.width = max(32, self.width)
        self.items = wp.array(
            np.asarray(entries, dtype=np.int32).reshape((-1, 3)),
            dtype=wp.vec3i,
            device=device,
        )

    def launch(self, kernel, descriptors):
        """Launch one stage over the precomputed per-rod ranges.

        Args:
            kernel (wp.Kernel): Packed Warp kernel accepting descriptors and a vec3i work map.
            descriptors (wp.array): Device array of per-rod structs in the order used by counts.

        Returns:
            result (None): The kernel writes its descriptor output fields; empty maps launch
                nothing.
        """
        if self.items.size:
            wp.launch(
                kernel,
                (self.items.size, self.width),
                inputs=[descriptors, self.items],
                device=self.items.device,
                # Recorded stages often have only one work item per environment.
                # Small CUDA blocks distribute work across multiprocessors.
                block_dim=32 if self.items.device.is_cuda else 256,
            )


def make_recorded_kernel(function, descriptor_type):
    """Wrap a per-item Warp function in a packed differentiable kernel.

    Args:
        function (wp.Function): Warp function with signature (descriptor, local_index), writing
            descriptor outputs.
        descriptor_type (type): Warp struct type accepted by function.

    Returns:
        result (wp.Kernel): Warp kernel with backward compilation enabled in the function's
            module.
    """

    def kernel(data: wp.array[descriptor_type], work: wp.array[wp.vec3i]):
        """Dispatch each valid work lane to its rod-local function.

        Args:
            data: Per-rod descriptor array referencing all inputs and outputs.
            work: Compact (rod, start, end) ranges indexed by the first launch
                dimension.

        Returns:
            result (None): Calls the supplied function for active lanes and writes its output
                fields.
        """
        group, lane = wp.tid()
        item = work[group]
        index = item[1] + lane
        if index < item[2]:
            function(data[item[0]], index)

    return wp.Kernel(
        kernel,
        key=function.key + "_packed",
        module=function.module,
        options={"enable_backward": True},
    )


class RecordedSchedule:
    """Cache stage work maps and allocate fresh buffers per evaluation."""

    def __init__(self, descriptor, kernels, counts, shapes, *, device):
        """Build a schedule for heterogeneous instances on one device.

        Args:
            descriptor: Warp struct type passed to each stage kernel.
            kernels: Ordered native Warp kernels, one per stage.
            counts: Per-instance sequences of stage work counts, without padding.
            shapes: Per-instance sequences of FP64 array shapes.
            device: Warp device or device alias for buffers and work maps.

        Returns:
            result (None): Caches immutable work maps and required arena capacity.
        """
        self.device = wp.get_device(device)
        self.descriptor = descriptor
        self.kernels = tuple(kernels)
        self.work = tuple(
            RecordedWork(stage, device=self.device)
            for stage in zip(*counts, strict=True)
        )
        if len(self.kernels) != len(self.work):
            raise ValueError("Each recorded stage requires one work map")
        self.size = sum(math.prod(shape) for group in shapes for shape in group)

    def arena(self):
        """Allocate storage for one evaluation.

        Returns:
            result (RecordedArena): A fresh FP64 primal/gradient arena sized for all instances.
        """
        return RecordedArena(self.size, device=self.device)

    def launch(self, frames):
        """Register descriptor owners and launch every stage in dependency order.

        Args:
            frames: Per-instance structs referencing inputs and fresh arena views.

        Returns:
            result (None): Enqueues kernels on the device's current stream and records
                native adjoints when a Warp Tape is active.
        """
        descriptors = recorded_descriptors(frames, self.descriptor, device=self.device)
        self.launch_descriptors(descriptors)

    def launch_descriptors(self, descriptors):
        """Launch a schedule with an already bound descriptor array.

        Args:
            descriptors (wp.array): Packed descriptors referencing inputs and fresh workspaces.

        Returns:
            result (None): Enqueues stages in dependency order, recording native adjoints if active.
        """
        for kernel, work in zip(self.kernels, self.work, strict=True):
            work.launch(kernel, descriptors)


class RecordedLayout:
    """Cache descriptor metadata and bind fresh pointers in bulk for each evaluation.

    Warp's public structured NumPy dtype supplies field offsets and array metadata.
    Shapes, strides and constants are compiled once from prototype descriptors;
    each binding copies that metadata and replaces only primal/gradient pointers.
    Intermediate Python array views are materialized only for requested outputs.
    Each evaluation still owns independent storage and uses native Warp adjoints.
    """

    def __init__(self, frames, inputs, arena, outputs):
        """Compile heterogeneous descriptors into a reusable pointer-binding plan.

        Args:
            frames (Sequence): Prototype Warp structs referencing inputs and arena views.
            inputs (Sequence[wp.array]): Distinct placeholder arrays in runtime binding order.
                Descriptor fields may use same-dtype views into a placeholder; their
                byte offsets and view metadata are compiled with the layout.
            arena (RecordedArena): Prototype workspace containing all intermediate values.
            outputs (Sequence[str]): Output array paths to expose per instance; dots select nested structs;
                fields may refer to workspace or runtime input aliases.

        Returns:
            result (None): Caches immutable metadata, pointer locations and output layouts.

        Raises:
            ValueError: If a placeholder is repeated or an output is neither workspace nor an input alias.
        """
        self.descriptor = frames[0]._cls
        self.device = arena.values.device
        self.size = arena.values.size
        dtype = _descriptor_dtype(self.descriptor)
        # Copy Warp's C representation, including nested-struct alignment.
        self.template = np.frombuffer(
            b"".join(bytes(frame.__ctype__()) for frame in frames), dtype=dtype
        ).copy()
        self.contracts = [(a.shape, a.strides, a.dtype) for a in inputs]
        indices = {id(a): i for i, a in enumerate(inputs)}
        if len(indices) != len(inputs):
            raise ValueError("Recorded layout placeholders must be distinct arrays")
        workspace, dynamic, constants = [], [], {}

        def visit(value, record_dtype, offset):
            """Collect array pointer locations in nested Warp structs.

            Args:
                value: Prototype Warp struct at the current nesting level.
                record_dtype (np.dtype): Corresponding structured NumPy dtype.
                offset (int): Byte offset within the packed descriptor table.

            Returns:
                result (None): Appends workspace/dynamic pointer patches and constants.
            """
            for name in value._cls.vars:
                field = getattr(value, name)
                field_dtype, relative = record_dtype.fields[name][:2]
                position = offset + relative
                if isinstance(field, wp.array):
                    data_slot = (position + field_dtype.fields["data"][1]) // 8
                    grad_slot = (position + field_dtype.fields["grad"][1]) // 8
                    flags_slot = (position + field_dtype.fields["flags"][1]) // 2
                    if field._ref is arena.values:
                        workspace.append(
                            (
                                data_slot,
                                grad_slot,
                                (field.ptr or 0) - (arena.values.ptr or 0),
                            )
                        )
                    elif id(field) in indices:
                        dynamic.append(
                            (data_slot, grad_slot, flags_slot, indices[id(field)], 0)
                        )
                    elif id(field._ref) in indices:
                        parent = field._ref
                        byte_offset = (field.ptr or 0) - (parent.ptr or 0)
                        if byte_offset < 0 or field.dtype != parent.dtype:
                            raise ValueError(
                                "Recorded input views must preserve the owner's dtype and offset"
                            )
                        if field.grad is not None and (
                            parent.grad is None
                            or field.grad.ptr - parent.grad.ptr != byte_offset
                        ):
                            raise ValueError(
                                "Recorded input views must alias their owner's adjoint"
                            )
                        dynamic.append(
                            (
                                data_slot,
                                grad_slot,
                                flags_slot,
                                indices[id(parent)],
                                byte_offset,
                            )
                        )
                    else:
                        constants[id(field)] = field
                elif hasattr(field, "_cls"):
                    visit(field, field_dtype, position)

        for i, frame in enumerate(frames):
            visit(frame, dtype, i * dtype.itemsize)
        self.workspace = np.asarray(workspace, dtype=np.uint64).reshape((-1, 3)).T
        self.dynamic = np.asarray(dynamic, dtype=np.uint64).reshape((-1, 5)).T
        self.constants = tuple(constants.values())
        # The template fixes the gradient pointers. Register constants with
        # the Tape only when they have gradient buffers.
        self.gradient_constants = tuple(a for a in self.constants if a.grad is not None)
        self.outputs = []
        view_offsets, view_shapes = [], []
        for frame in frames:
            row = []
            for name in outputs:
                value = frame
                for field in name.split("."):
                    value = getattr(value, field)
                if value._ref is arena.values:
                    row.append(("workspace", len(view_offsets)))
                    view_offsets.append(
                        ((value.ptr or 0) - (arena.values.ptr or 0)) // 8
                    )
                    view_shapes.append(value.shape)
                elif id(value) in indices:
                    row.append(("input", indices[id(value)]))
                else:
                    raise ValueError(
                        "Recorded outputs must be workspace views or input aliases"
                    )
            self.outputs.append(tuple(row))
        self.views = RecordedViews(view_offsets, view_shapes, device=self.device)

    def _input_metadata(self, inputs):
        """Validate runtime contracts and collect native pointers in one traversal.

        Args:
            inputs (tuple[wp.array | RecordedArray, ...]): Current bindings in placeholder
                order. Shared arrays or buffer references may occupy multiple positions.

        Returns:
            Pair of native pointer/flag metadata and unique gradient-bearing owners.
            Shared views contribute their allocation once. A binding continues to use
            the gradient buffer it referenced when it was created.

        Raises:
            ValueError: If an array or input count violates the compiled contract.
        """
        # Independent environments need no dictionary of per-array tuples. Besides
        # wasted work, that transient object graph causes avoidable GC pressure.
        cache = {} if len(set(inputs)) != len(inputs) else None
        retain_flag = wp._src.types.ARRAY_FLAG_RETAIN_GRAD
        owners = set()
        recording = wp._src.context.runtime.tape is not None

        def entries():
            """Yield validated metadata, reusing inspection only for shared arrays.

            Yields:
                result (tuple[int, int, int]): Primal pointer, adjoint pointer and flags.
            """
            for value, contract in zip(inputs, self.contracts, strict=True):
                cached = cache.get(value) if cache is not None else None
                if cached is not None:
                    if cached[0] != contract:
                        raise ValueError(
                            "Recorded inputs must match the layout's shape, strides, dtype and device"
                        )
                    yield cached[1]
                    continue
                if isinstance(value, RecordedArray):
                    if value.contract != contract or (
                        value.owner.device is not self.device
                        and value.owner.device != self.device
                    ):
                        raise ValueError(
                            "Recorded inputs must match the layout's shape, strides, dtype and device"
                        )
                    offset = value.offset * 8
                    gradient = value.gradient
                    if recording and gradient is not None:
                        owners.add(
                            value.owner if value.owner.grad is gradient else value
                        )
                    item = (
                        value.owner.ptr + offset if value.owner.ptr else 0,
                        gradient.ptr + offset
                        if gradient is not None and gradient.ptr
                        else 0,
                        0,
                    )
                    if cache is not None:
                        cache[value] = (contract, item)
                    yield item
                    continue
                shape, strides, dtype = contract
                if (
                    value.shape != shape
                    or value.strides != strides
                    or value.dtype != dtype
                    or (value.device is not self.device and value.device != self.device)
                ):
                    raise ValueError(
                        "Recorded inputs must match the layout's shape, strides, dtype and device"
                    )
                gradient = value.grad
                if recording and gradient is not None:
                    parent = value._ref
                    parent_gradient = (
                        parent.grad if isinstance(parent, wp.array) else None
                    )
                    if parent_gradient is not None and (
                        gradient._ref is parent_gradient or gradient is parent_gradient
                    ):
                        owners.add(parent)
                    else:
                        owners.add(value)
                item = (
                    value.ptr or 0,
                    (gradient.ptr or 0) if gradient is not None else 0,
                    retain_flag if value.retain_grad else 0,
                )
                if cache is not None:
                    cache[value] = (contract, item)
                yield item

        # Consume all entries so strict zip detects both short and long sequences.
        metadata = np.fromiter(
            entries(),
            dtype=[("data", np.uint64), ("grad", np.uint64), ("flags", np.uint16)],
        )
        return metadata, owners

    def bind_dense(self, inputs, views):
        """Expose dense arrays and per-row history from the same allocation.

        Args:
            inputs: Runtime arrays in descriptor order.
            views: Dense output layout from `RecordedArena.allocate_rows`.

        Returns:
            Device descriptors, batched outputs and per-row history references.
        """
        arena = RecordedArena(self.size, device=self.device)
        descriptors, history = self.bind(
            inputs,
            arena=arena,
            materialize_outputs=bool(self.outputs[0]),
            output_references=True,
        )
        return descriptors, views.bind(arena.values), history

    def bind(
        self,
        inputs,
        *,
        scalars=None,
        arena=None,
        materialize_outputs=True,
        output_references=False,
    ):
        """Bind the inputs and workspace to the compiled descriptors.

        Args:
            inputs (Sequence[wp.array | RecordedArray]): Runtime arrays or buffer references in placeholder order, with matching
                shapes, strides, precision and device. Gradient pointers may differ.
            scalars (dict[str, object] | None): Runtime values for top-level scalar fields,
                broadcast to every instance; e.g. a non-differentiable integration interval.
            arena (RecordedArena | None): Fresh workspace shared with another layout from the
                same prototype arena; None allocates independent storage for this binding.
            materialize_outputs (bool): Create all requested Python output views. False returns
                an empty output list so a caller with an explicit arena can expose views lazily.
            output_references (bool): Return references to workspace outputs for use
                by subsequent packed stages.

        Returns:
            result (tuple[wp.array, list[tuple[wp.array | RecordedArray, ...]]]): Uploaded
                descriptors and per-instance output bindings. Call array() on an output reference
                to get a Warp view. Descriptors keep the arrays alive through backward.

        Raises:
            ValueError: If inputs, scalar overrides or shared workspace violate the layout contract.
        """
        inputs = tuple(inputs)
        metadata, owners = self._input_metadata(inputs)
        if arena is None:
            arena = RecordedArena(self.size, device=self.device)
        elif arena.values.size != self.size or arena.values.device != self.device:
            raise ValueError(
                "Recorded workspace must match the layout's size and device"
            )
        table = self.template.copy()
        for name, value in (scalars or {}).items():
            if (
                name not in table.dtype.fields
                or table.dtype.fields[name][0].kind not in "biuf"
            ):
                raise ValueError(
                    "Recorded scalar overrides require top-level scalar fields"
                )
            table[name] = value
        words = table.view(np.uint64).reshape(-1)
        data_slots, grad_slots, offsets = self.workspace
        words[data_slots] = np.uint64(arena.values.ptr or 0) + offsets
        words[grad_slots] = np.uint64(arena.values.grad.ptr or 0) + offsets
        data_slots, grad_slots, flag_slots, sources, input_offsets = self.dynamic
        words[data_slots] = metadata["data"][sources] + input_offsets
        gradient_pointers = metadata["grad"][sources]
        words[grad_slots] = np.where(
            gradient_pointers, gradient_pointers + input_offsets, 0
        )
        table.view(np.uint16).reshape(-1)[flag_slots] = metadata["flags"][sources]
        descriptors = _upload_descriptors(table, self.descriptor, self.device)
        descriptors._recorded_references = (self, inputs, arena.values)
        _register_owners((*owners, *self.gradient_constants, arena.values))
        if not materialize_outputs:
            return descriptors, []
        views = self.views.bind(arena.values, references=output_references)
        outputs = [
            tuple(
                (
                    inputs[index].array()
                    if isinstance(inputs[index], RecordedArray)
                    and not output_references
                    else inputs[index]
                )
                if kind == "input"
                else views[index]
                for kind, index in row
            )
            for row in self.outputs
        ]
        return descriptors, outputs


@wp.struct
class _SeedCopy:
    """Flat views for one cotangent assignment.

    Attributes:
        source: Persistent incoming FP64 cotangent values.
        target: Current output's existing gradient buffer.
    """

    source: wp.array[wp.float64]
    target: wp.array[wp.float64]


@wp.kernel(enable_backward=False)
def _seed_cotangents(data: wp.array[_SeedCopy], work: wp.array[wp.vec3i]):
    """Assign disjoint output gradients before native reverse execution.

    Args:
        data: Source and destination views for each output.
        work: Compact (output, start, end) ranges for heterogeneous output sizes.

    Returns:
        result (None): Copies incoming cotangents into the existing adjoint storage.
    """
    group, lane = wp.tid()
    item = work[group]
    index = item[1] + lane
    if index < item[2]:
        entry = data[item[0]]
        entry.target[index] = entry.source[index]


class RecordedSeeds:
    """Reuse cotangent metadata across fresh recordings with heterogeneous outputs.

    Contiguous FP64 seeds on one device are assigned with one packed kernel when
    destination buffers are disjoint and do not overlap any source. Small seed
    sets and other cases use Warp's ordered assignments, including missing
    gradients and aliased views.
    """

    def __init__(self, cotangents):
        """Compile work ranges and source descriptors for persistent cotangents.

        Args:
            cotangents (Sequence[wp.array]): Incoming gradients in output order.
                Update values in place. Keep shapes, strides, device and addresses
                fixed. Different outputs may have different shapes.

        Returns:
            result (None): Stores the cotangents and reusable assignment metadata.
        """
        self.cotangents = tuple(cotangents)
        self.template = None
        # For a handful of seeds, descriptor upload costs more than direct copies.
        if len(self.cotangents) < 8:
            return
        self.device = self.cotangents[0].device
        if any(
            seed.dtype != wp.float64
            or not seed.is_contiguous
            or seed.device != self.device
            for seed in self.cotangents
        ):
            return
        self.work = RecordedWork(
            [seed.size for seed in self.cotangents], device=self.device
        )
        table = np.empty(len(self.cotangents), dtype=_descriptor_dtype(_SeedCopy))
        for index, seed in enumerate(self.cotangents):
            frame = _SeedCopy()
            frame.source = seed.flatten()
            frame.target = frame.source
            table[index] = frame.numpy_value()
        self.template = table
        self.sizes = np.asarray(
            [seed.size * 8 for seed in self.cotangents], dtype=np.uint64
        )
        starts = table["source"]["data"]
        order = np.argsort(starts)
        self.source_starts = starts[order]
        self.source_ends = np.maximum.accumulate((starts + self.sizes)[order])

    def _bind(self, outputs):
        """Bind fresh gradient pointers when parallel assignment is safe.

        Args:
            outputs (tuple[wp.array, ...]): Current outputs in cotangent order.

        Returns:
            result (wp.array | None): Device descriptors, or None to use
                Warp's ordered assignment semantics for this binding.

        Raises:
            ValueError: If the output count differs from the cotangent count.
        """
        if len(outputs) != len(self.cotangents):
            raise ValueError("Each recorded output requires one cotangent")
        if self.template is None:
            return None
        gradients = []
        for output, seed in zip(outputs, self.cotangents, strict=True):
            gradient = output.grad
            if (
                output.shape != seed.shape
                or gradient is None
                or gradient.dtype != wp.float64
                or gradient.shape != seed.shape
                or not gradient.is_contiguous
                or gradient.device != self.device
            ):
                return None
            gradients.append(gradient)
        starts = np.fromiter(
            (g.ptr or 0 for g in gradients), dtype=np.uint64, count=len(gradients)
        )
        active = self.sizes != 0
        begin, end = starts[active], (starts + self.sizes)[active]
        order = np.argsort(begin)
        if np.any(begin[order][1:] < np.maximum.accumulate(end[order])[:-1]):
            return None
        # Also reject source/destination dependencies: a preceding assignment may
        # change a later cotangent, so parallel copies would change Warp semantics.
        indices = np.searchsorted(self.source_starts, end, side="left") - 1
        if np.any((indices >= 0) & (self.source_ends[np.maximum(indices, 0)] > begin)):
            return None
        table = self.template.copy()
        table["target"]["data"] = starts
        descriptors = _upload_descriptors(table, _SeedCopy, self.device)
        descriptors._recorded_references = (self, outputs, tuple(gradients))
        return descriptors

    def _backward(self, tape, outputs, descriptors):
        """Seed a bound recording and execute its native adjoints.

        Args:
            tape (wp.Tape): Completed recording to differentiate.
            outputs (tuple[wp.array, ...]): Arrays receiving incoming gradients.
            descriptors (wp.array | None): Binding from _bind for this launch.

        Returns:
            result (None): Enqueues seed assignments and native backward kernels.
        """
        if descriptors is None:
            tape.backward(grads=dict(zip(outputs, self.cotangents, strict=True)))
        else:
            if self.work.items.size:
                wp.launch(
                    _seed_cotangents,
                    (self.work.items.size, self.work.width),
                    inputs=[descriptors, self.work.items],
                    device=self.device,
                    record_tape=False,
                )
            tape.backward()

    def backward(self, tape, outputs):
        """Seed fresh outputs and evaluate native Warp reverse-mode derivatives.

        Args:
            tape (wp.Tape): Completed recording, outside any active Tape or capture.
            outputs (Sequence[wp.array]): Current outputs in cotangent order. Their
                gradient pointers may change between calls. Use tape.zero() or
                tape.reset() to clear existing gradients.

        Returns:
            result (None): Enqueues assignments and backward on the current stream.
                Input and parameter gradients remain in their native .grad buffers.

        Raises:
            ValueError: If a Tape/capture is active or output/cotangent counts differ.
        """
        if wp._src.context.runtime.tape is not None:
            raise ValueError("Seed completed recordings outside an active Tape")
        outputs = tuple(outputs)
        if any(
            device.is_capturing
            for device in {
                id(output.device): output.device for output in outputs
            }.values()
        ):
            raise ValueError("Bind fresh cotangents outside CUDA capture")
        self._backward(tape, outputs, self._bind(outputs))


class RecordedGraph:
    """Replay a native Tape with bound CPU commands or a captured CUDA graph.

    Construct after recording, outside a Tape/capture. Input and cotangent arrays
    may be updated in place between launches; shapes, addresses, scalar kernel
    arguments and the recorded operation sequence stay fixed. Each launch clears
    gradients, recomputes every forward intermediate, and runs native adjoints.
    Outputs and gradients are reused, so copy results that must survive a replay.
    Unrecorded forward initialization must be explicit: pass accumulation buffers
    (for example an atomic-sum loss) in zero. Other forward host side effects cannot
    be replayed.
    """

    def __init__(self, tape, *, loss=None, grads=None, zero=()):
        """Warm native adjoints and prepare reusable forward and reverse launches.

        Args:
            tape (wp.Tape): Completed, nonempty recording containing only kernel
                launches on one device. Its inputs must still match recording.
            loss (wp.array | None): Recorded scalar loss whose seed is one.
            grads (dict[wp.array, wp.array] | None): Recorded outputs and persistent
                cotangent arrays. Supply these or loss, but not both.
            zero (Sequence[wp.array]): Forward accumulation buffers to zero before
                every replay; ordinary outputs that overwrite all entries need none.

        Returns:
            result (None): Stores the recording, buffers and captured graph. Warmup
                initializes native adjoints and leaves gradients cleared.

        Raises:
            ValueError: If objectives are missing/ambiguous, recording is empty,
                devices differ, or construction occurs inside a Tape or capture.
            NotImplementedError: If the recording contains callbacks, copies recorded
                only for backward, or unsupported kernel operations.
        """
        if wp._src.context.runtime.tape is not None:
            raise ValueError("Compile recorded graphs outside an active Tape")
        if (loss is None) == (not grads):
            raise ValueError(
                "Provide either a scalar loss or nonempty output cotangents"
            )
        if not tape.launches:
            raise ValueError("Provide a nonempty kernel recording")
        if any(callable(launch) for launch in tape.launches):
            raise NotImplementedError(
                "Recorded graphs require kernel-only Tapes; callbacks/copies cannot be replayed"
            )
        self.device = wp.get_device(tape.launches[0][5])
        if self.device.is_cuda and self.device.is_capturing:
            raise ValueError("Compile recorded graphs outside CUDA capture")
        if any(wp.get_device(launch[5]) != self.device for launch in tape.launches):
            raise ValueError("Recorded graph kernels must share one device")
        self.zero_arrays = tuple(zero)
        if any(value.device != self.device for value in self.zero_arrays):
            raise ValueError(
                "Forward initialization buffers must share the graph device"
            )
        self.tape = tape
        self.loss = loss
        self.grads = dict(grads) if grads is not None else None
        for output, seed in (self.grads or {}).items():
            if (
                output.grad is None
                or output.device != self.device
                or seed.device != self.device
                or seed.dtype != output.dtype
                or seed.shape != output.shape
            ):
                raise ValueError(
                    "Provide matching output gradients and seeds on the graph device"
                )
        # Own a snapshot independently of Tape.reset(), which clears its launch list.
        self.launches = tuple(
            (kernel, dim, max_blocks, tuple(inputs), tuple(outputs), device, block_dim)
            for kernel, dim, max_blocks, inputs, outputs, device, block_dim, _ in tape.launches
        )
        self.seeds = RecordedSeeds(tuple(self.grads.values())) if self.grads else None
        self.seed_outputs = tuple(self.grads) if self.grads else ()
        self.seed_descriptors = (
            self.seeds._bind(self.seed_outputs) if self.seeds else None
        )
        tape.zero()
        self._backward()
        tape.zero()
        if self.device.is_cpu:
            self.forward = tuple(
                self._command(launch, False) for launch in self.launches
            )
            self.reverse = tuple(
                self._command(launch, True) for launch in reversed(self.launches)
            )
            # A caller can clear or reuse the original Tape after preparation.
            self._reset = wp.Tape()
            self._reset.gradients.update(tape.gradients)
            return
        with wp.ScopedCapture(device=self.device, force_module_load=False) as capture:
            tape.zero()
            for value in self.zero_arrays:
                value.zero_()
            for (
                kernel,
                dim,
                max_blocks,
                inputs,
                outputs,
                device,
                block_dim,
            ) in self.launches:
                wp.launch(
                    kernel,
                    dim,
                    inputs=inputs,
                    outputs=outputs,
                    device=device,
                    max_blocks=max_blocks,
                    block_dim=block_dim,
                )
            self._backward()
        self.graph = capture.graph

    def _command(self, launch, adjoint):
        """Bind one CPU kernel to the retained primal and gradient buffers.

        Args:
            launch: Kernel, dimensions, block limit, inputs, outputs, device and block size.
            adjoint: Whether to bind the native reverse kernel.

        Returns:
            Warp launch command with fixed addresses and scalar arguments.
        """
        kernel, dim, blocks, inputs, outputs, device, width = launch
        return wp.launch(
            kernel,
            dim,
            inputs=inputs,
            outputs=outputs,
            device=device,
            max_blocks=blocks,
            block_dim=width,
            adjoint=adjoint,
            adj_inputs=[self.tape.get_adjoint(x) for x in inputs] if adjoint else [],
            adj_outputs=[self.tape.get_adjoint(x) for x in outputs] if adjoint else [],
            record_cmd=True,
            record_tape=False,
        )

    def _backward(self):
        """Assign the captured objective and run native adjoints.

        Returns:
            result (None): Enqueues batched cotangents or a scalar seed and backward.
        """
        if self.seeds is None:
            self.tape.backward(loss=self.loss)
        else:
            self.seeds._backward(self.tape, self.seed_outputs, self.seed_descriptors)

    def launch(self):
        """Recompute outputs and native gradients using the current input values.

        Returns:
            None. CPU execution is synchronous. CUDA work runs on the current stream.

        Raises:
            ValueError: If called inside an active Tape; differentiating graph replay
                itself is unsupported.
        """
        if wp._src.context.runtime.tape is not None:
            raise ValueError("Launch recorded graphs outside an active Tape")
        if self.device.is_cuda:
            wp.capture_launch(self.graph)
            return
        self._reset.zero()
        for value in self.zero_arrays:
            value.zero_()
        for command in self.forward:
            command.launch()
        if self.loss is not None:
            self.loss.grad.fill_(1.0)
        else:
            for output, seed in self.grads.items():
                output.grad.assign(seed)
        for command in self.reverse:
            command.launch()


class RecordedCPUGroup:
    """Run independent rod batches on a caller-owned thread pool.

    Prepare a separate evaluator, Tape and graph per partition. All writable
    storage, including arrays hidden in descriptors, must be disjoint across
    partitions. Immutable model data may be shared. Read results from each
    graph's bound output and gradient buffers after launch returns.
    """

    def __init__(self, graphs, *, executor):
        """Check the partitions once before repeated parallel evaluation.

        Args:
            graphs: Prepared CPU graphs with independent storage.
            executor: Persistent concurrent.futures.ThreadPoolExecutor.

        Returns:
            None. Retains the graphs and borrows the executor.
        """
        self.graphs = tuple(graphs)
        self.executor = executor
        if not self.graphs or any(not graph.device.is_cpu for graph in self.graphs):
            raise ValueError("Provide one or more CPU graphs")
        seen = set()
        for graph in self.graphs:
            buffers = {a.ptr for a in graph.zero_arrays}
            for grad in graph._reset.gradients.values():
                if isinstance(grad, RecordedGradientGroup):
                    buffers.update(g.ptr for g in grad.gradients if g.size)
                elif isinstance(grad, wp.array) and grad.size:
                    buffers.add(grad.ptr)
            if buffers & seen:
                raise ValueError(
                    "CPU partitions require independent gradients and workspaces"
                )
            seen.update(buffers)

    def launch(self):
        """Recompute all partitions and wait for completion before propagating errors.

        Returns:
            None. Each partition updates its own outputs and gradients in place.
        """
        if len(self.graphs) == 1:
            self.graphs[0].launch()
            return
        futures = [self.executor.submit(graph.launch) for graph in self.graphs]
        wait(futures)
        for future in futures:
            future.result()
