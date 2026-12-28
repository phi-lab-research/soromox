"""Static solver choice and elimination topology without numerical extras."""

import numpy as np
import pytest

from soromox import ModelRuntime
from soromox.execution import UnsupportedQueryError, backends
from soromox.execution.mechanics import layout
from soromox.execution.mechanics.blocks import dependency_levels, elimination_schedule
from tests.cases.mechanisms import floating_rod_with_payload, mixed_tree, serial_model
from tests.execution.test_runtime import Probe


def test_solver_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind the algorithm once while preserving a single diagnostic.

    Args:
        monkeypatch: Replace device access with the shared test backend.
    """
    probe = Probe()
    monkeypatch.setattr(backends, "load_backend", lambda name: probe)
    model = serial_model()
    assert model.prepare(backend="jax").forward_dynamics_solver == "dense"
    runtime = ModelRuntime.from_models(
        [model, model], backend="warp", forward_dynamics_solver="recursive"
    )
    assert runtime.forward_dynamics_solver == "recursive"
    with pytest.raises(AttributeError):
        runtime.forward_dynamics_solver = "dense"
    with pytest.raises(ValueError, match="forward_dynamics_solver"):
        model.prepare(backend="warp", forward_dynamics_solver="cg")
    with pytest.raises(UnsupportedQueryError):
        runtime.query("recursive_forward_dynamics")
    assert probe.calls == 0


def test_cell_partition() -> None:
    """Keep quadrature refinement independent of strain and joint blocks."""
    for intervals in (1, 4):
        schedule = elimination_schedule(
            layout.dynamics(serial_model(intervals), 2).path
        )
        assert (schedule.blocks[:, 1] - schedule.blocks[:, 0]).tolist() == [
            1,
            1,
            1,
            4,
            1,
        ]
        assert schedule.width == 4
    # The metric mounting point can cross a cell boundary after a length edit.
    merged = elimination_schedule(layout.dynamics(floating_rod_with_payload(), 2).path)
    assert merged.blocks[:, :2].tolist() == [[0, 6], [6, 18]]


def test_interior_fork_sources() -> None:
    """Both children contribute to one shared node inside the trunk."""
    path = layout.dynamics(mixed_tree(), 2).path
    schedule = elimination_schedule(path)
    assert schedule.blocks[:, 2].tolist() == [-1, 0, 0]
    _, _, _, _, begin, end = schedule.blocks[0]
    sources = schedule.sources[begin:end]
    children = sources[sources[:, 1] < 0]
    assert sorted(children[:, 2]) == [1, 2]
    assert children[0, 0] == children[1, 0] != 0
    assert schedule.blocks[1:, 3].tolist() == children[:, 0].tolist()


def test_dependency_levels() -> None:
    """Preserve storage order across uneven subtrees and independent roots."""
    levels = dependency_levels(np.array([-1, 0, 1, 0, -1, 4, 1, 3]))
    assert [level.tolist() for level in levels] == [[0, 4], [1, 3, 5], [2, 6, 7]]
    assert all(not level.flags.writeable for level in levels)
    assert dependency_levels(np.array([], dtype=int)) == ()
    with pytest.raises(ValueError, match="parents"):
        dependency_levels(np.array([0, 2, 0]))
