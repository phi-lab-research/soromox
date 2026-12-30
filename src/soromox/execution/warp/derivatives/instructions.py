"""Build and reuse immutable derivative instructions on the recording thread."""

from collections import OrderedDict
from dataclasses import dataclass
from threading import local
from typing import Any

import numpy as np
import warp as wp

from ...arrays import Data
from ...derivatives import DifferentiableQuery
from ..layouts import entities, layout_signature
from ..math.expressions import ExpressionGraph
from ..mechanics.inertia_solve import ForwardDynamicsStage
from .forward_dynamics import ImplicitSolveSlots
from .mechanics import record


@dataclass(frozen=True)
class _DerivativeInstructions:
    """Static derivative instructions for a single operation and input layout.

    Args:
        rows: Compacted instructions in dependency order.
        sources: Slot indices for the selected input scalars.
        targets: Slot indices for the output scalars.
        boundaries: Implicit solve sites between scalar instruction ranges.
        samples: Optional per-world material samples.
        invalid_slot: Switch diagnostic expression, or None on smooth paths.
        input_width: Number of primal scalars packed per world.
    """

    rows: wp.array
    """Four columns per instruction for operation, two sources and literal."""
    sources: wp.array
    """Input slots in tangent order."""
    targets: wp.array
    """Result slots in output order, allowing repeated indices."""
    boundaries: tuple[ImplicitSolveSlots, ...]
    """Solve boundaries in chronological order, with compact slot indices."""
    samples: tuple[wp.array, ...]
    """Device sample grids in graph input order."""
    invalid_slot: int | None
    """Recorded discontinuity check for active constraints."""
    input_width: int
    """Packed row width including inactive primal inputs."""


def _build_instructions(
    binding: DifferentiableQuery,
    values: dict[str, Any],
    selected: tuple[tuple[str, tuple | None], ...],
    stages: list[ForwardDynamicsStage],
    num_activation_times: int,
) -> _DerivativeInstructions:
    """Resolve scalar dependencies once for the requested input and output layout.

    Args:
        binding: Fixed query or step.
        values: Primal containers supplying shapes and static choices.
        selected: Active field keys in tangent order.
        stages: Primal accelerations and factors for this operation.
        num_activation_times: Number of impulse updates needed for this recording.

    Returns:
        Instructions independent of primal values and buffer addresses.
    """
    graph = ExpressionGraph()
    symbols = {}
    args = {}
    for name, x in values.items():
        if isinstance(x, Data):
            args[name] = {}
            for key, leaf in x._leaves.items():
                args[name][key] = symbols[name, key] = graph.input(leaf)
        elif isinstance(x, wp.array):
            args[name] = symbols[name, None] = graph.input(x)
        else:
            args[name] = x
    boundaries = []
    result = record(graph, binding, args, stages, boundaries, num_activation_times)
    if len(boundaries) != len(stages):
        raise RuntimeError("Integration and derivative stages disagree")
    sources = [
        graph.scalar(a).index for key in selected for a in np.ravel(symbols[key])
    ]
    targets = [graph.scalar(a).index for x in result for a in np.ravel(x)]
    roots = [slot for pair in boundaries for indices in pair for slot in indices]
    invalid = (
        graph.scalar(graph.invalid_derivative).index
        if graph.invalid_derivative != 0.0
        else None
    )
    if invalid is not None:
        roots.append(invalid)
    rows, slots = graph.compact(sources + targets + roots)
    device = binding.runtime.device
    return _DerivativeInstructions(
        wp.array(rows, dtype=wp.float64, device=device),
        wp.array([slots[i] for i in sources], dtype=int, device=device),
        wp.array([slots[i] for i in targets], dtype=int, device=device),
        tuple(
            ImplicitSolveSlots(
                slots[outputs[0]],
                wp.array([slots[i] for i in inputs], dtype=int, device=device),
            )
            for inputs, outputs in boundaries
        ),
        tuple(
            binding.runtime._ops.array(binding.runtime, grid) for grid in graph.samples
        ),
        None if invalid is None else slots[invalid],
        graph.input_width,
    )


class _DerivativeInstructionCache(local):
    """Keep a bounded set of instructions per runtime and recording thread."""

    def __init__(self) -> None:
        """Start an empty cache for this thread.

        Returns:
            None. Counters track lookups across query bindings.
        """
        self.entries: OrderedDict[tuple, _DerivativeInstructions] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get_or_build(
        self,
        binding: DifferentiableQuery,
        values: dict[str, Any],
        key: tuple,
        stages: list[ForwardDynamicsStage],
    ) -> _DerivativeInstructions:
        """Reuse derivative instructions on the recording thread and stream.

        Args:
            binding: Local query with one mechanical layout.
            values: Primal argument containers.
            key: Local field order, shapes, derivative selection, event count and stream.
            stages: Captured solve stages for this evaluation.

        Returns:
            Instructions, index maps and static sample grids.
        """
        run = binding.runtime
        model = run.models[0]
        indices = {id(x): i for i, x in enumerate(entities(model))}

        def field_id(x: tuple | None) -> tuple | None:
            """Resolve a leaf independently of the original model identity.

            Args:
                x: Storage key or a bare vector sentinel.

            Returns:
                Owner index and field name for a structured leaf.
            """
            return None if x is None else (indices[id(x[1])], x[2])

        signature, shapes, selected, num_activation_times, stream = key
        fields = tuple(
            (
                name,
                tuple(field_id(x) for x in field)
                if isinstance(values[name], Data)
                else field,
            )
            for name, field in signature
        )
        method = None
        if binding.name == "step":
            owner = binding.operation.__self__
            method = (
                owner.operator,
                owner.dt,
                owner.projection_max_iterations,
                owner.projection_tolerance,
            )
        identity = (
            layout_signature(model),
            run.num_worlds,
            run._frame_rows.get(model),
            run.dtype,
            run.forward_dynamics_solver,
            binding.name,
            binding.coordinates,
            binding.derivative_mode,
            binding.modes,
            method,
            num_activation_times,
            fields,
            shapes,
            tuple((name, field_id(x)) for name, x in selected),
            stream,
        )
        try:
            hash(identity)
        except TypeError:
            # Custom methods may lack an immutable key. Keep query-local reuse.
            return _build_instructions(
                binding, values, selected, stages, num_activation_times
            )
        if identity in self.entries:
            self.entries.move_to_end(identity)
            self.hits += 1
            return self.entries[identity]
        result = _build_instructions(
            binding, values, selected, stages, num_activation_times
        )
        self.misses += 1
        self.entries[identity] = result
        if len(self.entries) > 32:
            self.entries.popitem(last=False)
        return result
