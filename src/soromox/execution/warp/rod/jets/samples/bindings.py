"""Physical Jet bindings shared by planar and spatial material samples."""

from ..common import direction_rows, model_rows, reusable_rows


class SampleBindings:
    """Keep the descriptor table and its Jet views alive during graph replay."""

    def __init__(self, builder, recorder):
        """Prepare a shared descriptor for the authored model.

        Args:
            builder: Constructs one geometry-specific Jet descriptor.
            recorder: Rod geometry and physical defaults.
        """
        self.builder = builder
        self.recorder = recorder
        self.nominal = model_rows(builder, recorder, None, 1, 1)
        self.physical = None
        self.rows = None

    def resolve(self, parameters, q, dq):
        """Reuse descriptors while the underlying physical arrays stay bound.

        Args:
            parameters: Physical Jets or None for the authored model.
            q: State rows.
            dq: Direction rows grouped by state.

        Returns:
            Device descriptors for the requested design and directions.
        """
        if parameters is None:
            return self.nominal
        worlds, rows = q.shape[0], dq.shape[0]
        ordered = tuple(direction_rows(parameters, worlds, rows // worlds))
        if self.rows is None or not all(
            a is b for a, b in zip(self.rows, ordered, strict=True)
        ):
            if q.device.is_capturing:
                raise RuntimeError(
                    "Bind prepared Jet designs before CUDA graph capture"
                )
            self.physical = model_rows(
                self.builder, self.recorder, ordered, worlds, rows
            )
            self.rows = reusable_rows(ordered)
        return self.physical
