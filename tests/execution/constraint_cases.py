"""Independent checks of the original physical rows and generalized forces."""

from collections.abc import Callable

import numpy as np
import pytest

from soromox import NumericalError
from soromox import model as sm
from tests.cases.mechanisms import compliant_arm


def check_constraints(prepare: Callable, host: Callable) -> None:
    """Compare bilateral equations against the known two hinge geometry.

    Args:
        prepare: Backend binding for two double precision worlds.
        host: Native array conversion for assertions.
    """
    tree = compliant_arm()
    fixed = sm.world_frame.offset(sm.Transform(xyz=(0.9, 0, 0)))
    lock = sm.CoordinateConstraint("elbow", tree.joints[1].coordinate(), 0.0)
    for kind in ("point", "weld"):
        spec = tree.constrain(
            "bridge", fixed, tree.links[1].tip, kind=kind
        ).with_constraints(lock)
        run = prepare(spec.build())
        params = run.parameters()
        state = run.state(params)
        rows = run.constraint_equations(params, state)
        block = rows[spec.closures[0]]
        assert block.position_error.shape == (2, 3 if kind == "point" else 6)
        np.testing.assert_allclose(
            host(block.jacobian)[0, :3], [[0, 0], [0.9, 0], [0, -0.4]], atol=1e-12
        )
        result = run.constraint_dynamics(params, state)
        np.testing.assert_array_equal(host(result.rank), [2, 2])
        np.testing.assert_allclose(host(result.acceleration), 0, atol=1e-10)
        np.testing.assert_allclose(
            host(result.generalized_force), [[0, -0.8 * 9.81 * 0.2]] * 2, atol=1e-10
        )
        np.testing.assert_allclose(
            host(run.forward_dynamics(params, state)), 0, atol=1e-10
        )
        assert result.reactions[lock].shape == (2, 1)

    other = sm.CoordinateConstraint("other", tree.joints[1].coordinate(), 0.2)
    run = prepare(tree.with_constraints(other).build())
    params = run.parameters()
    state = run.state(params)
    projected = run.project_state(params, state, iterations=2)
    np.testing.assert_allclose(host(projected.q)[:, 1], 0.2)
    np.testing.assert_allclose(host(state.q), 0)
    run = prepare(tree.with_constraints(lock, other).build())
    params = run.parameters()
    with pytest.raises(NumericalError):
        run.project_state(params, run.state(params), iterations=2)
