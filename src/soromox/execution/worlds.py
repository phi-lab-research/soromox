"""Stable world IDs and occurrence order for each built model."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..model import Model


def group_worlds(models: Sequence[Model]) -> dict[Model, tuple[int, ...]]:
    """Record the global row corresponding to each local occurrence.

    Args:
        models: Built models in caller order.

    Returns:
        Global indices by model identity in first occurrence order.
    """
    if not models:
        raise ValueError("At least one world is required")
    rows = defaultdict(list)
    for i, model in enumerate(models):
        if not hasattr(model, "link_layouts"):
            raise TypeError("Expected a built Model for every world")
        rows[model].append(i)
    return {model: tuple(ids) for model, ids in rows.items()}
