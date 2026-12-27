"""Dense and recursive consistency for serial motion."""

from collections.abc import Callable
from typing import Any

import numpy as np

from soromox import model as sm
from soromox.execution.status import OPERATION_IDS, StatusCode
from tests.cases.mechanisms import compliant_arm, filtered_flexor


def check_recursion(
    backend: str, device: str, host: Callable[[Any], np.ndarray]
) -> None:
    """Compare recursive and dense serial dynamics.

    Args:
        backend: Numerical backend to prepare.
        device: Target device.
        host: Convert native results to NumPy for comparison.

    Returns:
        None. Check inverse effort, inertia products, accelerations and derivatives.
    """
    m = compliant_arm().build()
    run = m.prepare(
        backend=backend,
        device=device,
        dtype="float64",
        num_worlds=2,
        forward_dynamics_solver="recursive",
    )
    params = run.parameters()
    q = run._ops.array(run, [[0.1, 0.4], [0.5, -0.2]])
    v = run._ops.array(run, [[0.6, 0.3], [-0.7, 0.6]])
    x = run.state(params, q=q, v=v)
    mtx = host(run.inertia_matrix(params, x))
    np.testing.assert_allclose(
        host(run.inertia_product(params, x, q)),
        np.einsum("wij,wj->wi", mtx, host(q)),
        atol=1.0e-10,
    )
    effort = run.recursive_inverse_dynamics(params, x, q)
    np.testing.assert_allclose(
        host(effort), host(run.inverse_dynamics(params, x, q)), atol=1.0e-10
    )
    solve = run.query("forward_dynamics", wrt=("external_force",))
    a, record = solve.linearize(params, x, external_force=effort)
    np.testing.assert_allclose(host(a), host(q), atol=1.0e-8)
    with record:
        grad = record.vjp(q).external_force
        np.testing.assert_allclose(
            host(grad), np.linalg.solve(mtx, host(q)[..., None])[..., 0], atol=1.0e-8
        )

    invalid = run._ops.array(run, [[0.1, 0.4], [np.nan, -0.2]])
    for name in (
        "inertia_product",
        "recursive_inverse_dynamics",
        "forward_dynamics",
    ):
        inputs = (
            {"external_force": invalid}
            if name == "forward_dynamics"
            else {"acceleration": invalid}
        )
        _, status = run.query(name)(params, x, **inputs, errors="return")
        np.testing.assert_array_equal(host(status.code), [0, StatusCode.INVALID_INPUT])
        assert host(status.operation)[1] == OPERATION_IDS[name]


def moving_rod() -> sm.Model:
    """Build a free rod with an offset inertia at a fixed material distance.

    Returns:
        A rod whose attachment can change cells when the length changes.
    """
    link = filtered_flexor().root
    spec = sm.ModelSpec(link, root_joint=sm.JointSpec.free()).with_inertias(
        sm.InertiaSpec(
            "plate",
            link.frame(s=0.09),
            mass=0.035,
            com=(0.01, 0.02, 0.0),
            inertia_com=sm.diagonal_inertia(1e-5, 2e-5, 2e-5),
        )
    )
    return spec.build(
        spatial_discretization=sm.GVS.legendre(
            order=2, cells=2, strain_components=("kappa_y", "kappa_z")
        )
    )


def check_rod(
    model: sm.Model,
    backend: str,
    device: str,
    host: Callable[[Any], np.ndarray],
    compile_solve: Callable | None = None,
) -> None:
    """Compare direct elimination with the assembled equation at nonzero speed.

    Args:
        model: Serial mixed chain or free rod.
        backend: Execution backend.
        device: Native device.
        host: Convert an array for comparison.
        compile_solve: Optional native JIT wrapper.

    Returns:
        None. Check acceleration and per-world residuals.
    """
    run = model.prepare(
        backend=backend,
        device=device,
        dtype="float64",
        num_worlds=2,
        forward_dynamics_solver="recursive",
    )
    params = (
        run.parameters()
        .at[model.spec.root]
        .set(length=run.import_arrays(np.array([0.15, 0.23])))
    )
    shape = (2, model.num_generalized_velocities)
    rng = np.random.default_rng(16)
    delta = run.import_arrays(rng.normal(0, 0.1, shape))
    q = run.retract_configuration(run.state(params).q, delta)
    state = run.state(params, q=q, v=run.import_arrays(rng.normal(0, 0.02, shape)))
    force = run.import_arrays(rng.normal(0, 0.003, shape))
    terms = run.dynamics_terms(params, state)
    rhs = (
        host(force)
        - host(terms.coriolis_force)
        - host(terms.gravity_force)
        - host(terms.passive_force)
    )
    matrix = host(terms.inertia_matrix)
    solve = run.query("forward_dynamics")
    if compile_solve is not None:
        solve = compile_solve(solve, static_argnames=("errors",))
    actual, status = solve(params, state, external_force=force, errors="return")
    status.raise_if_failed()
    a = host(actual)
    np.testing.assert_allclose(
        a, np.linalg.solve(matrix, rhs[..., None])[..., 0], rtol=1e-7, atol=1e-7
    )
    np.testing.assert_allclose(
        np.einsum("wij,wj->wi", matrix, a), rhs, rtol=1e-7, atol=1e-8
    )
