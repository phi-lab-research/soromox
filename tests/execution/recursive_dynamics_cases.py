"""Dense and recursive consistency for serial motion."""

from collections.abc import Callable
from typing import Any

import numpy as np

from soromox import model as sm
from soromox.execution.status import OPERATION_IDS, StatusCode
from tests.cases.mechanisms import compliant_arm, filtered_flexor


def check_recursive_dynamics(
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
    model = compliant_arm().build()
    run = model.prepare(
        backend=backend,
        device=device,
        dtype="float64",
        num_worlds=2,
        forward_dynamics_solver="recursive",
    )
    params = run.parameters()
    q = run._ops.array(run, [[0.1, 0.4], [0.5, -0.2]])
    v = run._ops.array(run, [[0.6, 0.3], [-0.7, 0.6]])
    state = run.state(params, q=q, v=v)
    prescribed = run.import_arrays(np.array([[0.3, -0.7], [0.2, 0.6]]))
    matrix = host(run.inertia_matrix(params, state))
    np.testing.assert_allclose(
        host(run.inertia_product(params, state, prescribed)),
        np.einsum("wij,wj->wi", matrix, host(prescribed)),
        atol=1.0e-10,
    )
    effort = run.inverse_dynamics(params, state, prescribed)
    terms = run.dynamics_terms(params, state)
    expected = (
        (matrix @ host(prescribed)[..., None])[..., 0]
        + host(terms.coriolis_force)
        + host(terms.gravity_force)
        + host(terms.passive_force)
    )
    np.testing.assert_allclose(host(effort), expected, atol=1.0e-10)
    solve = run.query("forward_dynamics", wrt=("external_force",))
    a, record = solve.linearize(params, state, external_force=effort)
    np.testing.assert_allclose(host(a), host(prescribed), atol=1.0e-8)
    with record:
        grad = record.vjp(prescribed).external_force
        np.testing.assert_allclose(
            host(grad),
            np.linalg.solve(matrix, host(prescribed)[..., None])[..., 0],
            atol=1.0e-8,
        )

    invalid = run._ops.array(run, [[0.1, 0.4], [np.nan, -0.2]])
    for name in (
        "inertia_product",
        "inverse_dynamics",
        "forward_dynamics",
    ):
        inputs = (
            {"external_force": invalid}
            if name == "forward_dynamics"
            else {"acceleration": invalid}
        )
        _, status = run.query(name)(params, state, **inputs, errors="return")
        np.testing.assert_array_equal(host(status.code), [0, StatusCode.INVALID_INPUT])
        assert host(status.operation)[1] == OPERATION_IDS[name]


def floating_rod_with_payload() -> sm.Model:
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


def check_rod_dynamics(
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
    bias = (
        host(terms.coriolis_force)
        + host(terms.gravity_force)
        + host(terms.passive_force)
    )
    rhs = host(force) - bias
    matrix = host(terms.inertia_matrix)
    prescribed = run.import_arrays(rng.normal(0, 0.3, shape))
    required = run.inverse_dynamics(params, state, prescribed)
    np.testing.assert_allclose(
        host(required),
        (matrix @ host(prescribed)[..., None])[..., 0] + bias,
        rtol=1e-8,
        atol=1e-8,
    )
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


def check_forward_dynamics_derivatives(
    model: sm.Model,
    backend: str,
    device: str,
    host: Callable[[Any], np.ndarray],
    *,
    derivative_mode: str = "mixed",
) -> None:
    """Check solve derivatives against differences of independently assembled terms.

    Args:
        model: Serial model with a rod at its root.
        backend: Backend name.
        device: Execution device.
        host: Copy a native array to the host.
        derivative_mode: Differentiate the residual or the explicit elimination.

    Returns:
        None. Verify the implicit residual, transpose and shared load reduction.
    """
    run = model.prepare(
        backend=backend,
        device=device,
        num_worlds=2,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    array = run.import_arrays
    rng = np.random.default_rng(42)
    shape = (2, model.num_generalized_velocities)
    link = model.spec.root
    length = model.parameters[link].length
    params = run.parameters()
    lengths = np.array([0.15, 0.23])
    p = params.at[link].set(length=array(lengths))
    q = host(
        run.retract_configuration(run.state(p).q, array(rng.normal(0, 0.1, shape)))
    )
    v = rng.normal(0, 0.2, shape)
    x = run.state(p, q=array(q), v=array(v))
    dq = rng.normal(0, 0.05, q.shape)
    dv = rng.normal(0, 0.1, shape)
    dl = np.array([0.02, -0.03])
    df = rng.normal(0, 0.001, (1, shape[1]))
    force = array(rng.normal(0, 0.002, df.shape))
    op = run.query(
        "forward_dynamics",
        wrt=("state", length, "external_force"),
        derivative_mode=derivative_mode,
    )
    a, record = op.linearize(p, x, external_force=force)
    seed = rng.normal(size=shape)
    with record:
        da = host(
            record.jvp(
                state=x.tangent(q=array(dq), v=array(dv)),
                params=p.tangent({length: array(dl)}),
                external_force=array(df),
            )
        )
        grad = record.vjp(array(seed))
        pairing = (
            np.sum(host(grad.state.q) * dq)
            + np.sum(host(grad.state.v) * dv)
            + np.sum(host(grad.params[link].length) * dl)
            + np.sum(host(grad.external_force) * df)
        )
        np.testing.assert_allclose(np.sum(da * seed), pairing, rtol=1e-8, atol=1e-8)
    # Evaluate the assembled equations at fixed acceleration, including the
    # moving material point and its contribution to the gravity force.
    h = 1e-5
    loads = []
    for t in (h, -h):
        fields = p.at[link].set(length=array(lengths + t * dl))
        trial = run.state(fields, q=array(q + t * dq), v=array(v + t * dv))
        terms = run.dynamics_terms(fields, trial)
        loads.append(
            (host(terms.inertia_matrix) @ host(a)[..., None])[..., 0]
            + host(terms.coriolis_force)
            + host(terms.gravity_force)
            + host(terms.passive_force)
        )
    action = host(run.inertia_matrix(p, x)) @ da[..., None]
    np.testing.assert_allclose(
        action[..., 0], df - (loads[0] - loads[1]) / (2 * h), rtol=3e-5, atol=2e-7
    )
