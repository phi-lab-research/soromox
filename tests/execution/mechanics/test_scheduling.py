"""Independent checks of shared tree level schedules."""

import numpy as np
import pytest

from soromox.execution.mechanics.scheduling import LevelSchedule, dependency_levels


def test_dependency_levels() -> None:
    """Preserve storage order across uneven subtrees and independent roots."""
    levels = dependency_levels(np.array([-1, 0, 1, 0, -1, 4, 1, 3]))
    assert [level.tolist() for level in levels] == [[0, 4], [1, 3, 5], [2, 6, 7]]
    assert all(not level.flags.writeable for level in levels)
    assert dependency_levels(np.array([], dtype=int)) == ()
    with pytest.raises(ValueError, match="parents"):
        dependency_levels(np.array([0, 2, 0]))


def test_level_runs() -> None:
    """Restore storage order and track changing parents in a forest."""
    schedule = LevelSchedule.from_parents(np.array([-1, 0, 1, 0, -1, 4, 3, 5]))
    roots, branches = schedule.runs
    assert roots.nodes.tolist() == [[0, 4]]
    assert branches.nodes.tolist() == [[1, 3, 5], [2, 6, 7]]
    assert branches.parent_indices.tolist() == [[0, 0, 1], [0, 1, 2]]
    rows = np.concatenate([run.nodes.ravel() for run in schedule.runs])
    np.testing.assert_array_equal(rows[schedule.order], np.arange(len(rows)))
    assert not schedule.order.flags.writeable
    assert all(not run.parent_indices.flags.writeable for run in schedule.runs)
    assert not LevelSchedule.from_parents(np.array([], dtype=int)).runs
