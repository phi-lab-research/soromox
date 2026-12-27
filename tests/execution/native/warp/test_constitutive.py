"""Native material profiles."""

from unittest.mock import patch

import numpy as np

from soromox.execution.warp.derivatives import products
from tests.cases.mechanisms import compliant_arm
from tests.execution.constitutive_cases import check_observables


def test_observables(device: str) -> None:
    """Exercise Warp observables.

    Args:
        device: Execution device.
    """
    check_observables("warp", device, lambda x: x.numpy())


def test_direct_observables(device: str) -> None:
    """Read changed joint fields without constructing a derivative recording.

    Args:
        device: Execution device.
    """
    model = compliant_arm().build()
    run = model.prepare(backend="warp", device=device, dtype="float64", num_worlds=2)
    params = run.parameters()
    shoulder = model.joint_layouts[0].joint
    state = run.state(params, q=run._ops.array(run, [[0.5, 0.0]]))
    with patch.object(products, "record", side_effect=AssertionError):
        original = run.stiffness_matrix(params, state)
        params = params.at[shoulder].set(
            stiffness=run._ops.array(run, [2.0, 4.0]),
            rest=run._ops.array(run, [0.25, -0.25]),
        )
        changed = run.stiffness_matrix(params, state)
        energy = run.elastic_energy(params, state)
        force = run.elastic_force(params, state)
    np.testing.assert_allclose(changed.numpy()[:, 0, 0], [2.0, 4.0])
    np.testing.assert_allclose(energy.numpy(), [0.0625, 1.125])
    np.testing.assert_allclose(force.numpy()[:, 0], [0.5, 3.0])
    assert original.numpy()[0, 0, 0] == original.numpy()[1, 0, 0]
