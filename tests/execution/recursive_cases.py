"""Dense and recursive consistency for serial motion."""

import numpy as np

from tests.cases.mechanisms import compliant_arm


def check_recursion(backend, device, host):
    """Check mixed joint axes, controller actions and solve derivatives.

    Args:
        backend: Native execution backend.
        device: Runtime device.
        host: Conversion for numerical comparisons.
    """
    m = compliant_arm().build()
    run = m.prepare(backend=backend, device=device, dtype="float64", num_worlds=2)
    params = run.parameters()
    q = run._ops.array(run, [[0.1, 0.4], [0.5, -0.2]])
    v = run._ops.array(run, [[0.6, 0.3], [-0.7, 0.6]])
    x = run.state(params, q=q, v=v)
    effort = run.recursive_inverse_dynamics(params, x, q)
    np.testing.assert_allclose(
        host(effort), host(run.inverse_dynamics(params, x, q)), atol=1.0e-10
    )
    mtx = host(run.inertia_matrix(params, x))
    np.testing.assert_allclose(
        host(run.inertia_product(params, x, q)),
        np.einsum("wij,wj->wi", mtx, host(q)),
        atol=1.0e-10,
    )
    solve = run.query("recursive_forward_dynamics", wrt=("external_force",))
    a, record = solve.linearize(params, x, external_force=effort)
    np.testing.assert_allclose(host(a), host(q), atol=1.0e-8)
    with record:
        grad = record.vjp(q).external_force
        np.testing.assert_allclose(
            host(grad), np.linalg.solve(mtx, host(q)[..., None])[..., 0], atol=1.0e-8
        )
