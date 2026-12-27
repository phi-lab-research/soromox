"""Derivative products in Warp."""

from unittest.mock import patch

import numpy as np
import warp as wp

from soromox.execution.warp.derivatives import products
from tests.cases.mechanisms import compliant_arm
from tests.execution.derivative_cases import check_products


def test_products(device):
    """Exercise both physical references.

    Args:
        device: CPU or CUDA device.
    """
    check_products(
        lambda m: m.prepare(
            backend="warp", device=device, num_worlds=2, dtype="float64"
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


def test_independent_recordings(device: str) -> None:
    """Reuse static instructions while keeping live partials independent.

    Args:
        device: CPU or CUDA device.
    """
    model = compliant_arm().build()
    runtime = model.prepare(
        backend="warp", device=device, dtype="float64", num_worlds=2
    )
    params = runtime.parameters()
    state = runtime.state(params)
    link = model.spec.links[-1]
    changed = params.at[link].set(
        mass=wp.array([0.7, 0.9], dtype=wp.float64, device=device)
    )
    load = wp.array([[0.0, 1.0], [0.0, 1.0]], dtype=wp.float64, device=device)
    op = runtime.query("forward_dynamics", wrt=("external_force", "state"))
    with patch.object(products, "record", wraps=products.record) as record:
        with op.linearize(params, state, external_force=load)[1] as first:
            before = first.jvp(external_force=load).numpy()
            with op.linearize(changed, state, external_force=load)[1] as second:
                after = second.jvp(external_force=load).numpy()
            np.testing.assert_allclose(first.jvp(external_force=load).numpy(), before)
        assert record.call_count == 1
    np.testing.assert_allclose(after[:, 1], 1 / (0.02 + np.array([0.7, 0.9]) * 0.04))
    assert not np.allclose(before, after)


def test_force_solve(device: str) -> None:
    """Apply a saved Cholesky factor to shared force seeds in both directions.

    Args:
        device: CPU or CUDA device.
    """
    model = compliant_arm().build()
    run = model.prepare(backend="warp", device=device, dtype="float64", num_worlds=2)
    params = run.parameters()
    state = run.state(params, q=run._ops.array(run, [[0.1, 0.3], [0.0, 0.2]]))
    force = run._ops.array(run, [[1.0, 2.0]])
    seed = run._ops.array(run, [[0.25, 0.1], [0.1, -0.5]])
    inertia = run.inertia_matrix(params, state).numpy()
    for mode in ("mixed", "analytic"):
        op = run.query("forward_dynamics", wrt=("external_force",), derivatives=mode)
        with (
            patch.object(products, "record", side_effect=AssertionError),
            op.linearize(params, state, external_force=force)[1] as linear,
        ):
            changed = params.at[model.spec.links[-1]].set(
                mass=run._ops.array(run, [1.3])
            )
            op.linearize(changed, state, external_force=force)[1].close()
            direction = linear.jvp(external_force=force).numpy()
            gradient = linear.vjp(seed).external_force.numpy()
        np.testing.assert_allclose(
            (inertia @ direction[..., None])[..., 0],
            np.repeat(force.numpy(), 2, axis=0),
        )
        expected = np.linalg.solve(inertia, seed.numpy()[..., None])[..., 0]
        np.testing.assert_allclose(gradient, expected.sum(axis=0, keepdims=True))
