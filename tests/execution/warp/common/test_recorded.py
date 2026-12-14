"""Warp recordings, array ownership, gradient seeding and CUDA graph replay."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import warp as wp

from soromox.execution.warp.common.recorded import (
    RecordedArena,
    RecordedCPUGroup,
    RecordedGraph,
    RecordedLayout,
    RecordedSeeds,
    RecordedViews,
    RecordedWork,
    make_recorded_kernel,
    recorded_descriptors,
)


@wp.struct
class _Data:
    """Views used to check native adjoints through a packed struct.

    Attributes:
        x: Input FP64 vector view, overlapping another descriptor's input.
        scale: One-element constant FP64 scale array.
        y: Writable output vector retained by the recording arena.
    """

    x: wp.array[wp.float64]
    scale: wp.array[wp.float64]
    y: wp.array[wp.float64]


@wp.func
def _square(data: _Data, index: int):
    """Write a scaled square through a packed descriptor.

    Args:
        data: Descriptor holding an input view, constant scale and output view.
        index: Element index local to the descriptor.

    Returns:
        result (None): Writes data.y[index] for the native-adjoint ownership regression.
    """
    data.y[index] = data.scale[0] * data.x[index] * data.x[index]


_kernel = make_recorded_kernel(_square, _Data)


def test_packed_descriptor_lifetime_and_gradient_reset(native_warp_device):
    """Keep descriptor constants alive and reset gradients through overlapping views.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        result (None): Checks garbage-collection safety, repeated backward/zero and
            rerecording after reset.
    """
    device = native_warp_device
    x = wp.array(
        [2.0, 3.0, 4.0, 5.0], dtype=wp.float64, device=device, requires_grad=True
    )
    work = RecordedWork([2, 3], device=device)

    def evaluate():
        """Record scaled squares on two overlapping input views.

        Returns:
            result (list[wp.array]): List of two output views sharing an owned retained arena.
        """
        arena = RecordedArena(5, device=device)
        frames = []
        for i, view in enumerate((x[:2], x[1:])):
            data = _Data()
            data.x = view
            data.scale = wp.array([3.0 + i], dtype=wp.float64, device=device)
            data.y = arena.empty(view.shape)
            frames.append(data)
        descriptors = recorded_descriptors(frames, _Data, device=device)
        work.launch(_kernel, descriptors)
        return [d.y for d in frames]

    with wp.Tape() as tape:
        outputs = evaluate()
    # Only the recorded descriptors retain their constant scale arrays now.
    gc.collect()
    seeds = {y: wp.ones_like(y) for y in outputs}
    for _ in range(2):
        tape.backward(grads=seeds)
        np.testing.assert_array_equal(x.grad.numpy(), [12.0, 42.0, 32.0, 40.0])
        tape.zero()
        np.testing.assert_array_equal(x.grad.numpy(), np.zeros(4))
        for y in outputs:
            np.testing.assert_array_equal(y.grad.numpy(), np.zeros(y.shape))
    tape.reset()
    with tape:
        outputs = evaluate()
    tape.backward(grads={y: wp.ones_like(y) for y in outputs})
    np.testing.assert_array_equal(x.grad.numpy(), [12.0, 42.0, 32.0, 40.0])


@wp.struct
class _NestedData:
    """Nested array metadata and scalar constants for reusable binding tests.

    Attributes:
        terms: Input, scale and output views used by the native square function.
        shift: Scalar constant added to every output.
        y: Alias of terms.y exported by the layout.
        x: Alias of the runtime input exported without allocating another view.
    """

    terms: _Data
    shift: wp.float64
    y: wp.array[wp.float64]
    x: wp.array[wp.float64]


@wp.func
def _shifted_square(data: _NestedData, index: int):
    """Evaluate a nonlinear expression through nested and aliased descriptors.

    Args:
        data: Nested input and output metadata, with a constant shift.
        index: Element index within this instance.

    Returns:
        result (None): Writes the scaled square plus shift to the aliased output.
    """
    data.y[index] = (
        data.terms.scale[0] * data.terms.x[index] * data.terms.x[index] + data.shift
    )


_nested_kernel = make_recorded_kernel(_shifted_square, _NestedData)


def test_cached_layout_rebinds_nested_views_and_preserves_recordings(
    native_warp_device,
):
    """Rebind overlapping inputs while retaining independent outputs and adjoints.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        result (None): Checks heterogeneous shapes, nested metadata, changing gradient
            pointers, constant lifetimes, and zero/reset across multiple recordings.
    """
    device = native_warp_device
    arena = RecordedArena(5, device=device)
    placeholders = [wp.empty(n, dtype=wp.float64, device=device) for n in (2, 3)]
    scale = wp.array([3.0], dtype=wp.float64, device=device, requires_grad=True)
    frames = []
    for i, x in enumerate(placeholders):
        terms = _Data()
        terms.x, terms.scale, terms.y = x, scale, arena.empty(x.shape)
        frame = _NestedData()
        frame.terms, frame.y, frame.x, frame.shift = terms, terms.y, x, float(i)
        frames.append(frame)
    layout = RecordedLayout(frames, placeholders, arena, ("y", "x"))
    work = RecordedWork([2, 3], device=device)
    del frames, placeholders, arena, terms, frame
    gc.collect()
    x = wp.array(
        [2.0, 3.0, 4.0, 5.0], dtype=wp.float64, device=device, requires_grad=True
    )
    second = wp.array(
        [1.0, 2.0, 3.0, 4.0], dtype=wp.float64, device=device, requires_grad=True
    )
    # Gradient-free prototype inputs may acquire gradients at runtime, and later
    # bindings must never overwrite descriptors retained by earlier Tape launches.
    for _ in range(2):
        with wp.Tape() as tape:
            descriptors, outputs = layout.bind([x[:2], x[1:]])
            work.launch(_nested_kernel, descriptors)
            descriptors, other_outputs = layout.bind([second[:2], second[1:]])
            work.launch(_nested_kernel, descriptors)
        gc.collect()
        np.testing.assert_array_equal(outputs[0][0].numpy(), [12.0, 27.0])
        np.testing.assert_array_equal(outputs[1][0].numpy(), [28.0, 49.0, 76.0])
        np.testing.assert_array_equal(other_outputs[1][0].numpy(), [13.0, 28.0, 49.0])
        seeds = {row[0]: wp.ones_like(row[0]) for row in outputs + other_outputs}
        for _ in range(2):
            tape.backward(grads=seeds)
            np.testing.assert_array_equal(x.grad.numpy(), [12.0, 36.0, 24.0, 30.0])
            np.testing.assert_array_equal(second.grad.numpy(), [6.0, 24.0, 18.0, 24.0])
            np.testing.assert_array_equal(scale.grad.numpy(), [97.0])
            tape.zero()
            np.testing.assert_array_equal(x.grad.numpy(), np.zeros(4))
            for row in outputs + other_outputs:
                np.testing.assert_array_equal(
                    row[0].grad.numpy(), np.zeros(row[0].shape)
                )
        tape.reset()
    # Disabling gradients is also a supported runtime binding change.
    plain = wp.array([2.0, 3.0, 4.0, 5.0], dtype=wp.float64, device=device)
    plain_views = [plain[:2], plain[1:]]
    descriptors, outputs = layout.bind(plain_views, scalars={"shift": 7.0})
    work.launch(_nested_kernel, descriptors)
    np.testing.assert_array_equal(outputs[0][0].numpy(), [19.0, 34.0])
    assert outputs[0][1] is plain_views[0]
    assert outputs[1][1] is plain_views[1]
    with pytest.raises(ValueError, match="scalar fields"):
        layout.bind(plain_views, scalars={"terms": 0.0})
    with pytest.raises(ValueError, match="shape, strides, dtype and device"):
        layout.bind([x[:1], x[1:]])
    with pytest.raises(ValueError, match="shape, strides, dtype and device"):
        layout.bind([x[::2], x[1:]])
    with pytest.raises(ValueError):
        layout.bind([x[:2]])
    # A later invalid input must not partially register earlier valid owners.
    with wp.Tape() as failed:
        with pytest.raises(ValueError, match="shape, strides, dtype and device"):
            layout.bind([x[:2], x[:1]])
        assert not failed.gradients


def test_recorded_graph_updates_inputs_and_cotangents(native_warp_device):
    """Replay native adjoints with changed values after releasing the source Tape.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        result (None): Checks output/gradient freshness, alias lifetime and graph reset
            behavior on both devices.
    """
    device = native_warp_device
    x = wp.array([2.0, 3.0], dtype=wp.float64, device=device, requires_grad=True)
    scale = wp.array([3.0], dtype=wp.float64, device=device, requires_grad=True)
    arena = RecordedArena(2, device=device)
    data = _Data()
    data.x, data.scale, data.y = x, scale, arena.empty((2,))
    output = data.y
    cotangent = wp.ones_like(output, requires_grad=False)
    with wp.Tape() as tape:
        descriptors = recorded_descriptors([data], _Data, device=device)
        RecordedWork([2], device=device).launch(_kernel, descriptors)
    graph = RecordedGraph(tape, grads={output: cotangent})
    tape.reset()
    del tape, data, descriptors, arena
    gc.collect()
    for values, factor, seed in (
        ([4.0, 5.0], 7.0, [2.0, -1.0]),
        ([1.0, -2.0], 3.0, [-3.0, 4.0]),
    ):
        x.assign(np.asarray(values))
        scale.assign(np.asarray([factor]))
        cotangent.assign(np.asarray(seed))
        graph.launch()
        np.testing.assert_allclose(output.numpy(), factor * np.square(values))
        np.testing.assert_allclose(
            x.grad.numpy(), 2.0 * factor * np.asarray(values) * seed
        )
        np.testing.assert_allclose(
            scale.grad.numpy(), [np.dot(np.square(values), seed)]
        )


def test_recorded_graph_rejects_missing_forward_operations():
    """Reject callbacks whose forward behavior cannot be recovered from a Tape.

    Returns:
        result (None): Checks explicit errors for empty recordings and backward-only callbacks.
    """
    x = wp.zeros(1, dtype=wp.float64, device="cpu", requires_grad=True)
    with pytest.raises(ValueError, match="nonempty kernel recording"):
        RecordedGraph(wp.Tape(), grads={x: wp.ones_like(x)})

    def backward():
        """Provide a callback with no replayable forward operation.

        Returns:
            result (None): Performs no numerical work.
        """

    tape = wp.Tape()
    tape.record_func(backward, [x])
    with pytest.raises(NotImplementedError, match="kernel-only"):
        RecordedGraph(tape, grads={x: wp.ones_like(x)})


@wp.kernel
def _squared_loss(values: wp.array[wp.float64], loss: wp.array[wp.float64]):
    """Accumulate a scalar objective requiring explicit forward initialization.

    Args:
        values: Input FP64 vector.
        loss: One-element loss buffer, zeroed before this kernel.

    Returns:
        result (None): Adds each squared input to loss[0].
    """
    i = wp.tid()
    wp.atomic_add(loss, 0, values[i] * values[i])


def test_recorded_graph_initializes_accumulated_loss(native_warp_device):
    """Clear an atomic loss before every captured forward and backward execution.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        result (None): Checks scalar loss and input gradients after repeated replay.
    """
    device = native_warp_device
    x = wp.array([2.0, 3.0], dtype=wp.float64, device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_squared_loss, 2, inputs=[x], outputs=[loss], device=device)
    graph = RecordedGraph(tape, loss=loss, zero=[loss])
    for values in ([4.0, 5.0], [1.0, -2.0], [4.0, 5.0]):
        x.assign(np.asarray(values))
        graph.launch()
        np.testing.assert_array_equal(loss.numpy(), [np.dot(values, values)])
        np.testing.assert_array_equal(x.grad.numpy(), 2.0 * np.asarray(values))


def test_compiled_views_keep_metadata_and_gradient_bindings_independent(
    native_warp_device,
):
    """Keep cached interfaces and overlapping adjoints independent across fresh bindings.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        result (None): Verifies native kernels, replacement gradient buffers, empty
            views and allocation lifetime without retaining owners in the layout.
    """
    device = native_warp_device
    layout = RecordedViews([0, 1, 4], [(2,), (3,), (0, 2)], device=device)
    values = wp.array(
        [2.0, 3.0, 4.0, 5.0], dtype=wp.float64, device=device, requires_grad=True
    )
    first = layout.bind(values)
    old_gradient = values.grad
    # Exercise native array/ctypes caches before constructing more views.
    np.testing.assert_array_equal(first[0].numpy(), [2.0, 3.0])
    first_type = first[0].__ctype__()
    first[0].retain_grad = True
    first[0].mark_read()
    values.grad = wp.zeros_like(values, requires_grad=False)
    second = layout.bind(values)
    assert not second[0].retain_grad
    assert not second[0]._is_read
    assert second[0].__ctype__() is not first_type
    assert first[0].grad.ptr == old_gradient.ptr
    assert second[0].grad.ptr == values.grad.ptr
    assert second[2].shape == (0, 2)
    assert second[2].grad.shape == (0, 2)
    for views, gradient in ((first, old_gradient), (second, values.grad)):
        loss = wp.zeros(1, dtype=wp.float64, device=device, requires_grad=True)
        with wp.Tape() as tape:
            for view in views[:2]:
                wp.launch(
                    _squared_loss,
                    view.size,
                    inputs=[view],
                    outputs=[loss],
                    device=device,
                )
        tape.backward(loss)
        np.testing.assert_array_equal(gradient.numpy(), [4.0, 12.0, 8.0, 10.0])
        tape.reset()
    plain = wp.array([7.0, 8.0, 9.0, 10.0], dtype=wp.float64, device=device)
    plain_views = layout.bind(plain)
    assert plain_views[0].grad is None
    np.testing.assert_array_equal(plain_views[0].numpy(), [7.0, 8.0])
    np.testing.assert_array_equal(first[0].numpy(), [2.0, 3.0])
    owner = weakref.ref(plain)
    del plain
    gc.collect()
    assert owner() is not None
    del plain_views
    gc.collect()
    assert owner() is None
    with pytest.raises(ValueError, match="sufficient contiguous"):
        layout.bind(wp.empty(3, dtype=wp.float64, device=device))
    with pytest.raises(ValueError, match="sufficient contiguous"):
        layout.bind(values[::2])


@pytest.mark.parametrize("retain", [False, True])
def test_layout_preserves_runtime_retained_gradient_flags(retain, native_warp_device):
    """Honor Warp's retained-gradient bit when binding external output arrays.

    Args:
        retain (bool): Whether the seeded output gradient survives native backward.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        result (None): Checks primal, input adjoint and output gradient semantics.
    """
    device = native_warp_device
    placeholder = wp.empty(1, dtype=wp.float64, device=device)
    output_placeholder = wp.empty_like(placeholder)
    data = _Data()
    data.x, data.y = placeholder, output_placeholder
    data.scale = wp.array([3.0], dtype=wp.float64, device=device)
    layout = RecordedLayout(
        [data],
        [placeholder, output_placeholder],
        RecordedArena(0, device=device),
        ("y",),
    )
    work = RecordedWork([1], device=device)
    x = wp.array([2.0], dtype=wp.float64, device=device, requires_grad=True)
    y = wp.zeros_like(x)
    y.retain_grad = retain
    with wp.Tape() as tape:
        descriptors, outputs = layout.bind([x, y])
        work.launch(_kernel, descriptors)
    assert outputs[0][0] is y
    tape.backward(grads={y: wp.ones_like(y, requires_grad=False)})
    np.testing.assert_array_equal(y.numpy(), [12.0])
    np.testing.assert_array_equal(x.grad.numpy(), [12.0])
    np.testing.assert_array_equal(y.grad.numpy(), [1.0 if retain else 0.0])


def test_layout_rebinds_shared_and_independent_inputs(native_warp_device):
    """Refresh shared metadata after changing gradient buffers and parameter sharing.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        result (None): Checks native values, shared/independent adjoints, retained
            gradients and input-count validation across fresh bindings.
    """
    device = native_warp_device
    arena = RecordedArena(4, device=device)
    frames, placeholders = [], []
    for _ in range(2):
        frame = _Data()
        frame.x = wp.empty(2, dtype=wp.float64, device=device)
        frame.scale = wp.empty(1, dtype=wp.float64, device=device)
        frame.y = arena.empty((2,))
        frames.append(frame)
        placeholders.extend((frame.x, frame.scale))
    layout = RecordedLayout(frames, placeholders, arena, ("y",))
    work = RecordedWork([2, 2], device=device)
    x = wp.array([2.0, 3.0], dtype=wp.float64, device=device, requires_grad=True)
    scales = [
        wp.array([v], dtype=wp.float64, device=device, requires_grad=True)
        for v in (4.0, 7.0)
    ]
    for shared in (True, False, True):
        selected = [scales[0], scales[0] if shared else scales[1]]
        x.grad = wp.zeros_like(x, requires_grad=False)
        for scale in scales:
            scale.grad = wp.zeros_like(scale, requires_grad=False)
        with wp.Tape() as tape:
            descriptors, outputs = layout.bind([x, selected[0], x, selected[1]])
            work.launch(_kernel, descriptors)
        tape.backward(
            grads={row[0]: wp.ones_like(row[0], requires_grad=False) for row in outputs}
        )
        factors = [float(scale.numpy()[0]) for scale in selected]
        np.testing.assert_allclose(
            x.grad.numpy(), 2.0 * np.array([2.0, 3.0]) * sum(factors)
        )
        np.testing.assert_allclose(scales[0].grad.numpy(), [26.0 if shared else 13.0])
        np.testing.assert_allclose(scales[1].grad.numpy(), [0.0 if shared else 13.0])
        tape.reset()
        np.testing.assert_array_equal(x.grad.numpy(), [0.0, 0.0])
    for invalid in ([x], [x, scales[0], x, scales[1], x], [x, x, x, scales[0]]):
        with pytest.raises(ValueError):
            layout.bind(invalid)


@pytest.mark.parametrize("compiled", [False, True])
def test_replaced_view_gradient_is_reset(compiled, native_warp_device):
    """Reset a view's replacement adjoint without clearing unrelated parent storage.

    Args:
        compiled: Use a cached layout rather than direct descriptor serialization.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Checks native adjoints and reset ownership after view.grad replacement.
    """
    device = native_warp_device
    source = wp.array(
        [2.0, 3.0, 4.0], dtype=wp.float64, device=device, requires_grad=True
    )
    view = source[:2]
    view.grad = wp.zeros_like(view, requires_grad=False)
    arena = RecordedArena(2, device=device)
    data = _Data()
    data.x = view
    data.scale = wp.array([3.0], dtype=wp.float64, device=device)
    data.y = arena.empty((2,))
    work = RecordedWork([2], device=device)
    if compiled:
        layout = RecordedLayout([data], [view], arena, ("y",))
    with wp.Tape() as tape:
        if compiled:
            descriptors, rows = layout.bind([view])
            output = rows[0][0]
        else:
            descriptors = recorded_descriptors([data], _Data, device=device)
            output = data.y
        work.launch(_kernel, descriptors)
    tape.backward(grads={output: wp.ones_like(output, requires_grad=False)})
    np.testing.assert_array_equal(view.grad.numpy(), [12.0, 18.0])
    np.testing.assert_array_equal(source.grad.numpy(), 0.0)
    tape.reset()
    np.testing.assert_array_equal(view.grad.numpy(), 0.0)


@pytest.mark.parametrize("outputs_retained", [False, True])
def test_retained_references_preserve_captured_adjoint(
    outputs_retained, native_warp_device
):
    """Bind retained operands after their owner's adjoint has been replaced.

    Args:
        outputs_retained: Pass results between packed stages as retained references.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Checks input aliases, independent adjoint lifetimes and Tape reset.
    """
    device = native_warp_device
    owner = wp.array(
        [2.0, 3.0, 4.0], dtype=wp.float64, device=device, requires_grad=True
    )
    views = RecordedViews([1], [(2,)], device=device)
    reference = views.reference(owner, 0)
    previous_gradient = owner.grad
    owner.grad = wp.zeros_like(owner, requires_grad=False)
    arena = RecordedArena(2, device=device)
    frame = _NestedData()
    frame.x = reference.array()
    frame.terms.x = frame.x
    frame.terms.scale = wp.array([3.0], dtype=wp.float64, device=device)
    frame.y = frame.terms.y = arena.empty((2,))
    layout = RecordedLayout([frame], [frame.x], arena, ("y", "x"))
    with wp.Tape() as tape:
        descriptors, outputs = layout.bind(
            [reference], output_references=outputs_retained
        )
        RecordedWork([2], device=device).launch(_nested_kernel, descriptors)
    output, alias = outputs[0]
    if outputs_retained:
        assert alias is reference
        output, alias = output.array(), alias.array()
    assert isinstance(alias, wp.array)
    assert alias.grad.ptr == previous_gradient.ptr + 8
    tape.backward(grads={output: wp.ones_like(output, requires_grad=False)})
    np.testing.assert_array_equal(previous_gradient.numpy(), [0.0, 18.0, 24.0])
    np.testing.assert_array_equal(owner.grad.numpy(), 0.0)
    tape.reset()
    np.testing.assert_array_equal(previous_gradient.numpy(), 0.0)


@pytest.mark.parametrize("gradients", [False, True])
def test_layout_binds_input_owner_subviews(gradients, native_warp_device):
    """Patch heterogeneous overlapping input views relative to a shared owner.

    Args:
        gradients: Whether the runtime owner has an adjoint allocation.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Checks nonzero offsets, native gradients and null adjoint pointers.
    """
    device = native_warp_device
    arena = RecordedArena(5, device=device)
    placeholder = wp.empty(4, dtype=wp.float64, device=device)
    frames = []
    for view in (placeholder[1:3], placeholder[1:]):
        frame = _Data()
        frame.x = view
        frame.y = arena.empty(view.shape)
        frame.scale = wp.array([3.0], dtype=wp.float64, device=device)
        frames.append(frame)
    layout = RecordedLayout(frames, [placeholder], arena, ("y",))
    owner = wp.array(
        [2.0, 3.0, 4.0, 5.0], dtype=wp.float64, device=device, requires_grad=gradients
    )
    with wp.Tape() as tape:
        descriptors, outputs = layout.bind([owner])
        RecordedWork([2, 3], device=device).launch(_kernel, descriptors)
    np.testing.assert_array_equal(outputs[0][0].numpy(), [27.0, 48.0])
    np.testing.assert_array_equal(outputs[1][0].numpy(), [27.0, 48.0, 75.0])
    tape.backward(
        grads={row[0]: wp.ones_like(row[0], requires_grad=False) for row in outputs}
    )
    if gradients:
        np.testing.assert_array_equal(owner.grad.numpy(), [0.0, 36.0, 48.0, 30.0])
        tape.reset()
        np.testing.assert_array_equal(owner.grad.numpy(), 0.0)


def test_grouped_native_gradients_reset_and_replacement(native_warp_device):
    """Reset heterogeneous native adjoints together without moving their storage.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Checks repeated backward/zero/reset, overlapping-group rejection,
        replacement adjoints and preservation of an older gradient allocation.
    """
    from soromox.execution.warp.common.recorded import RecordedGradientGroup

    device = native_warp_device
    roots = [
        wp.array(
            np.arange(n, dtype=float) + 1,
            dtype=wp.float64,
            device=device,
            requires_grad=True,
        )
        for n in (0, 2, 37, 263)
    ]
    addresses = [value.grad.ptr for value in roots]
    group = RecordedGradientGroup(roots)
    arena = RecordedArena(sum(value.size for value in roots), device=device)
    frames = []
    for root in roots:
        frame = _Data()
        frame.x = root
        frame.y = arena.empty(root.shape)
        frame.scale = wp.array([3.0], dtype=wp.float64, device=device)
        frames.append(frame)
    layout = RecordedLayout(frames, roots, arena, ("y",))
    work = RecordedWork([root.size for root in roots], device=device)
    with wp.Tape() as tape:
        group.register()
        descriptors, outputs = layout.bind(roots)
        work.launch(_kernel, descriptors)
    assert [value.grad.ptr for value in roots] == addresses
    assert group.values in tape.gradients
    seeds = {row[0]: wp.ones_like(row[0], requires_grad=False) for row in outputs}
    for _ in range(2):
        tape.backward(grads=seeds)
        for root in roots:
            np.testing.assert_array_equal(root.grad.numpy(), 6 * root.numpy())
        tape.zero()
        for root in roots:
            np.testing.assert_array_equal(root.grad.numpy(), 0.0)
    tape.reset()
    previous = roots[1].grad
    previous.fill_(7.0)
    roots[1].grad = wp.zeros_like(roots[1], requires_grad=False)
    with pytest.raises(ValueError, match="replacing"):
        group.register()
    replacement = RecordedGradientGroup(roots)
    with wp.Tape() as other:
        replacement.register()
        descriptors, outputs = layout.bind(roots)
        work.launch(_kernel, descriptors)
    other.backward(
        grads={row[0]: wp.ones_like(row[0], requires_grad=False) for row in outputs}
    )
    other.reset()
    np.testing.assert_array_equal(previous.numpy(), 7.0)
    for root in roots:
        np.testing.assert_array_equal(root.grad.numpy(), 0.0)
    overlap = roots[2][:2]
    with pytest.raises(ValueError, match="overlap"):
        RecordedGradientGroup([roots[2], overlap])


def test_grouped_native_gradients_cuda_replay(native_warp_device):
    """Replay native derivatives and grouped clearing with fixed CUDA addresses.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Checks changed inputs and repeated replay; skips on CPU.
    """
    from soromox.execution.warp.common.recorded import RecordedGradientGroup

    device = native_warp_device
    if not device.is_cuda:
        pytest.skip("Grouped gradient CUDA replay")
    roots = [
        wp.full(n, 2.0, dtype=wp.float64, device=device, requires_grad=True)
        for n in (3, 129, 257)
    ]
    group = RecordedGradientGroup(roots)
    arena = RecordedArena(sum(root.size for root in roots), device=device)
    frames = []
    for root in roots:
        frame = _Data()
        frame.x, frame.y = root, arena.empty(root.shape)
        frame.scale = wp.array([3.0], dtype=wp.float64, device=device)
        frames.append(frame)
    layout = RecordedLayout(frames, roots, arena, ("y",))
    with wp.Tape() as tape:
        group.register()
        descriptors, outputs = layout.bind(roots)
        RecordedWork([root.size for root in roots], device=device).launch(
            _kernel, descriptors
        )
    graph = RecordedGraph(
        tape,
        grads={row[0]: wp.ones_like(row[0], requires_grad=False) for row in outputs},
    )
    tape.reset()
    for value in (4.0, 7.0):
        for root in roots:
            root.fill_(value)
        graph.launch()
        for root in roots:
            np.testing.assert_array_equal(root.grad.numpy(), 6 * value)


def test_grouped_gradients_with_native_kernels_and_independent_tapes(
    native_warp_device,
):
    """Keep overlapping groups local to each recording and native array ownership.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Checks native kernel accumulation, independent reset scopes, and reset
        of an older recording after a primal receives a replacement gradient buffer.
    """
    from soromox.execution.warp.common.recorded import RecordedGradientGroup

    device = native_warp_device
    roots = [
        wp.full(257, float(i + 1), dtype=wp.float64, device=device, requires_grad=True)
        for i in range(3)
    ]
    losses = [
        wp.zeros(1, dtype=wp.float64, device=device, requires_grad=True)
        for _ in range(2)
    ]
    groups = [RecordedGradientGroup(roots[:2]), RecordedGradientGroup(roots[1:])]
    tapes = [wp.Tape(), wp.Tape()]
    for i, (group, tape, loss) in enumerate(zip(groups, tapes, losses, strict=True)):
        with tape:
            group.register()
            for root in roots[i : i + 2]:
                wp.launch(_squared_loss, root.size, [root, loss], device=device)
        tape.backward(loss)
    np.testing.assert_array_equal(roots[0].grad.numpy(), 2.0)
    np.testing.assert_array_equal(roots[1].grad.numpy(), 8.0)
    np.testing.assert_array_equal(roots[2].grad.numpy(), 6.0)
    tapes[0].reset()
    np.testing.assert_array_equal(roots[0].grad.numpy(), 0.0)
    np.testing.assert_array_equal(roots[1].grad.numpy(), 0.0)
    np.testing.assert_array_equal(roots[2].grad.numpy(), 6.0)
    previous = roots[2].grad
    roots[2].grad = wp.full(257, 9.0, dtype=wp.float64, device=device)
    tapes[1].reset()
    np.testing.assert_array_equal(previous.numpy(), 0.0)
    np.testing.assert_array_equal(roots[2].grad.numpy(), 9.0)


@wp.kernel
def _scaled_square(
    x: wp.array[wp.float64], scale: wp.array[wp.float64], y: wp.array[wp.float64]
):
    """Write squares with a shared differentiable scale.

    Args:
        x: Input vector for one heterogeneous instance.
        scale: Shared scalar parameter.
        y: Output vector for this instance.

    Returns:
        result (None): Writes scaled squares for native-adjoint checks.
    """
    i = wp.tid()
    y[i] = scale[0] * x[i] * x[i]


def test_seeds_rebind_fresh_heterogeneous_outputs_and_replay(native_warp_device):
    """Compare packed seeds, ordinary backward and graph replay on fresh storage.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        result (None): Checks differing shapes, an input/output alias, shared parameter
            gradients, changed seed values, owner reset and independent recordings.
    """
    device = native_warp_device
    variables = [
        wp.array(
            np.arange(n) + 1.0, dtype=wp.float64, device=device, requires_grad=True
        )
        for n in (2, 5, 3, 7, 4, 1, 8, 9)
    ]
    scale = wp.array([3.0], dtype=wp.float64, device=device, requires_grad=True)
    cotangents = [
        wp.ones(shape, dtype=wp.float64, device=device)
        for shape in ((2,), (1, 5), (3,), (7,), (4,), (1,), (8,), (9,), (2,), (0, 2))
    ]
    plan = RecordedSeeds(cotangents)
    retained = []
    for iteration in range(2):
        cotangents[1].fill_(2.0 + iteration)
        outputs = [wp.empty_like(x, requires_grad=True) for x in variables]
        with wp.Tape() as tape:
            for x, y in zip(variables, outputs, strict=True):
                wp.launch(
                    _scaled_square,
                    x.size,
                    inputs=[x, scale],
                    outputs=[y],
                    device=device,
                )
        outputs[1] = outputs[1].reshape((1, 5))
        outputs.extend(
            (
                variables[0],
                wp.empty((0, 2), dtype=wp.float64, device=device, requires_grad=True),
            )
        )
        grads = dict(zip(outputs, cotangents, strict=True))
        tape.backward(grads=grads)
        expected = [x.grad.numpy().copy() for x in (*variables, scale)]
        tape.zero()
        assert plan._bind(tuple(outputs)) is not None
        launch_count = len(tape.launches)
        plan.backward(tape, outputs)
        assert len(tape.launches) == launch_count
        for x, gradient in zip((*variables, scale), expected, strict=True):
            np.testing.assert_allclose(x.grad.numpy(), gradient)
        retained.append((tape, outputs))
        if device.is_cuda:
            graph = RecordedGraph(tape, grads=grads)
            assert graph.seed_descriptors is not None
            tape.reset()
            cotangents[0].fill_(4.0)
            graph.launch()
            first = variables[0].numpy()
            np.testing.assert_allclose(variables[0].grad.numpy(), 24.0 * first + 1.0)
            np.testing.assert_allclose(
                scale.grad.numpy(),
                [
                    4.0 * np.sum(first**2)
                    + (2.0 + iteration) * np.sum(variables[1].numpy() ** 2)
                    + sum(np.sum(x.numpy() ** 2) for x in variables[2:])
                ],
            )
            cotangents[0].fill_(1.0)
        tape.reset()
    assert retained[0][1][0].ptr != retained[1][1][0].ptr
    with pytest.raises(ValueError, match="one cotangent"):
        plan.backward(wp.Tape(), [])
    with wp.Tape(), pytest.raises(ValueError, match="outside an active Tape"):
        plan.backward(wp.Tape(), retained[-1][1])


@pytest.mark.parametrize(
    "case",
    ["destinations", "source_dependency", "missing", "strided", "float32", "duplicate"],
)
def test_seed_fallback_preserves_warp_assignment_order(case, native_warp_device):
    """Preserve native assignment semantics when parallel copying is unsafe.

    Args:
        case: Overlap, missing buffer, unsupported storage, or duplicate-output case.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        result (None): Checks gradients and source dependencies against ordinary backward.
    """
    device = native_warp_device
    dtype = wp.float32 if case == "float32" else wp.float64
    owner = wp.zeros(6, dtype=dtype, device=device, requires_grad=True)
    outputs = [owner[:3], owner[3:]]
    seeds = [wp.full(3, value, dtype=dtype, device=device) for value in (2.0, 5.0)]
    if case == "destinations":
        outputs[1] = owner[2:5]
    elif case == "source_dependency":
        seeds[1] = outputs[0].grad
    elif case == "missing":
        outputs[0] = wp.zeros(3, dtype=dtype, device=device)
    elif case == "strided":
        outputs = [owner[::2], owner[1::2]]
    elif case == "duplicate":
        outputs[1] = outputs[0]
    for _ in range(6):
        outputs.append(wp.zeros(1, dtype=dtype, device=device, requires_grad=True))
        seeds.append(wp.ones(1, dtype=dtype, device=device))
    plan = RecordedSeeds(seeds)
    assert plan._bind(tuple(outputs)) is None
    tape = wp.Tape()
    tape.backward(grads=dict(zip(outputs, seeds, strict=True)))
    expected = [output.grad.numpy().copy() for output in outputs]
    owner.grad.zero_()
    if case == "missing":
        outputs[0].grad = None
    plan.backward(tape, outputs)
    for output, gradient in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(output.grad.numpy(), gradient)
    if case == "missing":
        assert outputs[0].grad is seeds[0]


def test_parallel_recordings():
    """Exercise independent adjoints and reject duplicate worker storage.

    Returns:
        None. Verifies fresh gradients after each synchronous group launch.
    """
    runs = []
    for i in range(3):
        x = wp.full(2, float(i + 1), dtype=wp.float64, device="cpu", requires_grad=True)
        loss = wp.zeros(1, dtype=wp.float64, device="cpu", requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(_squared_loss, 2, inputs=[x], outputs=[loss], device="cpu")
        runs.append((x, RecordedGraph(tape, loss=loss, zero=[loss])))
    with ThreadPoolExecutor(max_workers=2) as pool:
        graphs = [graph for _, graph in runs]
        with pytest.raises(ValueError, match="independent"):
            RecordedCPUGroup([graphs[0], graphs[0]], executor=pool)
        group = RecordedCPUGroup(graphs, executor=pool)
        for offset in (0.0, -2.5):
            for i, (x, _) in enumerate(runs):
                x.fill_(i + offset)
            group.launch()
            for x, graph in runs:
                np.testing.assert_array_equal(x.grad.numpy(), 2 * x.numpy())
                np.testing.assert_array_equal(
                    graph.loss.numpy(), [np.sum(x.numpy() ** 2)]
                )


def test_short_recorded_ranges(native_warp_device):
    """Check work distribution for many small, uneven rod workloads.

    Args:
        native_warp_device: CPU or CUDA device for the packed launch.

    Returns:
        None. Verifies that padded lanes do not change the per-rod ranges.
    """
    counts = [0, 1, 3, 5] * 16
    work = RecordedWork(counts, device=native_warp_device)
    assert work.width == (32 if native_warp_device.is_cuda else 5)
    assert RecordedWork(counts * 16, device=native_warp_device).width == 5
    np.testing.assert_array_equal(
        work.items.numpy(),
        [(i, 0, n) for i, n in enumerate(counts) if n],
    )
