"""Static solver choice and elimination topology without numerical extras."""

import pytest

from soromox import ModelRuntime
from soromox import model as sm
from soromox.execution import UnsupportedQueryError, backends
from soromox.execution.mechanics import layout
from soromox.execution.mechanics.blocks import elimination_schedule
from soromox.execution.mechanics.coordinate_impedance import (
    decompose_coordinate_impedance,
)
from tests.cases.mechanisms import floating_rod_with_payload, mixed_tree, serial_model
from tests.execution.integration_cases import compound_joint, compound_tree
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


def test_compound_partition() -> None:
    """Merge only motions coupled by a load within the same joint."""
    wrist = compound_joint()
    isolated = wrist.spec.with_passive_elements().build()
    for model in (isolated, compound_tree()):
        terms = layout.build_dynamics_layout(model, 1).coordinate_impedance
        assert terms.coupled_joint_blocks == ()
    description = layout.build_dynamics_layout(wrist, 1)
    path = description.motion_traversal
    assert elimination_schedule(path).width == 1
    spans = description.coordinate_impedance.coupled_joint_blocks
    assert spans == ((0, 2),)
    schedule = elimination_schedule(path, spans)
    assert schedule.blocks[:, :2].tolist() == [[0, 2]]
    assert schedule.prefixes[:, 2:].tolist() == [[1, 1]]


def test_compound_and_branch_impedance() -> None:
    """Keep a local wrist block only while its coupling is independent of the branches."""
    tree = compound_tree()
    spec = tree.spec
    wrist = spec.joints[1]
    local = sm.CoordinateImpedance(
        "local",
        coordinates=tuple(wrist.coordinate(motion=m) for m in wrist.motions),
        rest=(0.0, 0.0),
        stiffness=((1.0, -1.0), (-1.0, 1.0)),
        damping=((0.0, 0.0), (0.0, 0.0)),
    )
    branches = sm.CoordinateImpedance(
        "branches",
        coordinates=tuple(
            link.strain_coordinate(component="kappa_z") for link in spec.links[1:]
        ),
        rest=(0.0, 0.0),
        stiffness=((0.0, 0.0), (0.0, 0.0)),
        damping=((1.0, -1.0), (-1.0, 1.0)),
    )
    for load, expected in ((branches, ((7, 9),)), (spec.passive_elements[0], ())):
        model = spec.with_passive_elements(local, load).build(
            spatial_discretization=tree.link_layouts[0].spatial_discretization
        )
        description = layout.build_dynamics_layout(model, 1)
        spans = description.coordinate_impedance.coupled_joint_blocks
        assert spans == expected
        schedule = elimination_schedule(description.motion_traversal, spans)
        for partition in (None, schedule):
            correction = decompose_coordinate_impedance(model, 0.01, schedule=partition)
            assert correction is not None
            assert correction.local_coordinate_impedance.coupled_joint_blocks == spans
            assert len(correction.local_coordinate_impedance.pairs) == (
                4 if spans else 0
            )


def test_cell_partition() -> None:
    """Keep quadrature refinement independent of strain and joint blocks."""
    for intervals in (1, 4):
        schedule = elimination_schedule(
            layout.build_dynamics_layout(serial_model(intervals), 2).motion_traversal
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
    merged = elimination_schedule(
        layout.build_dynamics_layout(floating_rod_with_payload(), 2).motion_traversal
    )
    assert merged.blocks[:, :2].tolist() == [[0, 6], [6, 18]]


def test_interior_fork_sources() -> None:
    """Both children contribute to one shared node inside the trunk."""
    path = layout.build_dynamics_layout(mixed_tree(), 2).motion_traversal
    schedule = elimination_schedule(path)
    assert schedule.blocks[:, 2].tolist() == [-1, 0, 0]
    _, _, _, _, begin, end = schedule.blocks[0]
    sources = schedule.sources[begin:end]
    children = sources[sources[:, 1] < 0]
    assert sorted(children[:, 2]) == [1, 2]
    assert children[0, 0] == children[1, 0] != 0
    assert schedule.blocks[1:, 3].tolist() == children[:, 0].tolist()
