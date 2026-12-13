"""Dense output views for the existing packed recording kernels."""

from ...common.recorded import RecordedArena, RecordedViews


class DenseOutputs:
    """Reserve contiguous output columns in a homogeneous recording arena."""

    def __init__(self, arena, shapes, names, evaluators):
        """Build row views for descriptors and batch views for the caller.

        Args:
            arena: Prototype arena for the entire evaluation.
            shapes: Per-rod workspace shapes.
            names: Fields with a leading axis of length one.
            evaluators: Repeated references to a single prepared rod.

        Returns:
            None. Stores the view layout and per-rod prototype buffers.
        """
        if any(e is not evaluators[0] for e in evaluators):
            raise ValueError("Dense outputs require a single shared model")
        count = len(evaluators)
        offsets, dimensions = [], []
        self.rows = [{} for _ in range(count)]
        for name in names:
            shape = shapes[name]
            offsets.append(arena.offset)
            dimensions.append((count, *shape[1:]))
            for row in self.rows:
                row[name] = arena.empty(shape)
        self.views = RecordedViews(offsets, dimensions, device=arena.values.device)

    def bind(self, layout, inputs):
        """Bind dense results and retain packed references to optional history.

        Args:
            layout: Compiled per-rod descriptors exposing only history fields.
            inputs: Runtime state and parameter bindings.

        Returns:
            Descriptors, dense output arrays and one history tuple per rod.
        """
        arena = RecordedArena(layout.size, device=layout.device)
        descriptors, history = layout.bind(
            inputs,
            arena=arena,
            materialize_outputs=bool(layout.outputs[0]),
            output_references=True,
        )
        return descriptors, self.views.bind(arena.values), history
