"""Reuse immutable Warp expression programs without retaining numeric recordings."""

from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from ..arrays import Data
from ..derivatives import DifferentiableQuery
from .layouts import entities, layout_signature


def program(
    binding: DifferentiableQuery,
    values: dict[str, Any],
    key: tuple,
    build: Callable[[], Any],
) -> Any:
    """Reuse a program on the recording thread and stream.

    Args:
        binding: Local query with one mechanical layout.
        values: Primal argument containers.
        key: Local field order, shapes, derivative selection and stream.
        build: Construct the immutable expression tables on a miss.

    Returns:
        Program containing instructions, index maps and static sample grids.
    """
    run = binding.runtime
    model = run.models[0]
    pool = run._programs
    if not hasattr(pool, "entries"):
        pool.entries = OrderedDict()
    indices = {id(x): i for i, x in enumerate(entities(model))}

    def field_id(x: tuple | None) -> tuple | None:
        """Resolve a leaf independently of the original model identity.

        Args:
            x: Storage key or a bare vector sentinel.

        Returns:
            Owner index and field name for a structured leaf.
        """
        return None if x is None else (indices[id(x[1])], x[2])

    signature, shapes, selected, stream = key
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
        method = owner.operator, owner.dt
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
        fields,
        shapes,
        tuple((name, field_id(x)) for name, x in selected),
        stream,
    )
    try:
        hash(identity)
    except TypeError:
        # Custom methods may lack an immutable key. Keep query-local reuse.
        return build()
    if identity in pool.entries:
        pool.entries.move_to_end(identity)
        pool.hits = getattr(pool, "hits", 0) + 1
        return pool.entries[identity]
    result = build()
    pool.builds = getattr(pool, "builds", 0) + 1
    pool.entries[identity] = result
    if len(pool.entries) > 32:
        pool.entries.popitem(last=False)
    return result
