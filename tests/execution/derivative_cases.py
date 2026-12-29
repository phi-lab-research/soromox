"""Check recorded products against closed form dynamics and virtual work."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import soromox as smx
from soromox import model as sm
from soromox.execution.runtime import ModelRuntime
from tests.cases.mechanisms import bending_rod, compliant_arm, filtered_flexor
from tests.execution.integration_cases import midpoint, rotor


def check_products(
    prepare: Callable[[sm.Model], ModelRuntime],
    array: Callable[..., Any],
    host: Callable[[Any], np.ndarray],
) -> None:
    """Compare products on the articulated and tendon examples.

    Args:
        prepare: Bind two worlds in float64.
        array: Native array constructor.
        host: Convert to NumPy.

    Returns:
        None. Check the analytical products and transpose identities.
    """
    model = compliant_arm().build()
    run = prepare(model)
    params = run.parameters()
    q = array([[0.1, 0.4], [0.5, -0.2]])
    v = array([[0.6, 0.3], [-0.7, 0.6]])
    state = run.state(params, q=q, v=v)
    prescribed = run.import_arrays(np.array([[0.3, -0.7], [0.2, 0.6]]))
    matrix = host(run.inertia_matrix(params, state))
    effort = run.inverse_dynamics(params, state, prescribed)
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

    link = model.spec.links[1]
    mass = model.parameters[link].mass
    p = run.parameters().at[link].set(mass=array([0.7, 0.9]))
    x = run.state(p)
    direction = p.tangent({mass: array([1.0, 1.0])})
    op = run.query("forward_dynamics", wrt=(mass,))
    assert op.explain()["derivative_mode"] == "mixed"
    with pytest.raises(ValueError, match="mixed"):
        run.query("forward_dynamics", derivative_mode="invalid")
    a, linear = op.linearize(p, x, external_force=array([[1.0, 0.0]]))
    expected = 9.81 * 0.2 * 0.02 / (0.02 + np.array([0.7, 0.9]) * 0.04) ** 2
    seed = array([[0.0, 1.0], [0.0, 1.0]])
    with linear:
        for _ in range(2):
            np.testing.assert_allclose(
                host(linear.jvp(params=direction))[:, 1], expected
            )
            np.testing.assert_allclose(
                host(linear.vjp(seed).params[link].mass), expected
            )
        with pytest.raises(ValueError):
            linear.vjp(array([[1.0]]))
    with pytest.raises(RuntimeError):
        linear.vjp(seed)
    with pytest.raises(smx.UnsupportedQueryError):
        run.query("forward_dynamics", derivative_mode="analytic")
    automatic = run.query("forward_dynamics", derivative_mode="autodiff", wrt=(mass,))
    assert automatic.explain()["derivative_mode"] == "autodiff"
    with automatic.linearize(p, x, external_force=array([[1.0, 0.0]]))[1] as linear:
        np.testing.assert_allclose(host(linear.jvp(params=direction))[:, 1], expected)
        np.testing.assert_allclose(host(linear.vjp(seed).params[link].mass), expected)
    _, terms = run.query("dynamics_terms", wrt=(mass,)).jvp(
        p, x, tangents={"params": direction}
    )
    np.testing.assert_allclose(host(terms.inertia_matrix)[:, 1, 1], 0.04)
    np.testing.assert_allclose(host(terms.gravity_force)[:, 1], -9.81 * 0.2)
    np.testing.assert_allclose(host(terms.coriolis_force), 0.0)
    np.testing.assert_allclose(host(terms.passive_force), 0.0)
    _, effort = run.query("inverse_dynamics", wrt=(mass,)).jvp(
        p, x, a, tangents={"params": direction}
    )
    np.testing.assert_allclose(host(effort)[:, 1], host(a)[:, 1] * 0.04 - 9.81 * 0.2)
    model = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    )
    run = prepare(model)
    density = model.parameters[model.spec.root].density
    p = run.parameters()
    x = run.state(p, q=array([[0.02]]), v=array([[0.1]]))
    u = run.control(flexor=array([[1.0]]))
    solver = run.integrator(smx.RK4(), dt=0.0001)
    for mode in ("mixed", "autodiff"):
        step = solver.query(
            "step", derivative_mode=mode, wrt=("state", density, "control")
        )
        assert step.explain()["derivative_mode"] == mode
        y, linear = step.linearize(p, x, u)
        with linear:
            dy = linear.jvp(state=x.tangent(q=array([[1.0], [1.0]])))
            grad = linear.vjp(y.tangent(v=array([[1.0], [1.0]])))
            du = u.tangent(flexor=array([[1.0]]))
            response = host(linear.jvp(control=du).v)
            assert np.any(response)
            np.testing.assert_allclose(
                host(grad.control.flexor), response.sum(), rtol=1e-8
            )
            np.testing.assert_allclose(host(dy.v), -0.02851443, rtol=2e-6)
            np.testing.assert_allclose(host(grad.state.q), host(dy.v), rtol=1e-9)
            np.testing.assert_allclose(
                host(grad.params[model.spec.root].density), 2 * 4.55013874e-7, rtol=1e-6
            )

    # For midpoint, dv_next/dz = dt * (1 - dt / (2 * time_constant)).
    run = prepare(rotor())
    p = run.parameters()
    x = run.state(p)
    u = run.control(motor=array([[1.0], [2.0]]))
    seed = array([[1.0], [1.0]])
    rates = run.query("state_derivative", wrt=("state", "control"))
    with rates.linearize(p, x, u)[1] as record:
        change = record.jvp(
            state=x.tangent(actuator_state=seed), control=u.tangent(motor=seed)
        )
        np.testing.assert_allclose(host(change.v_dot), 1.0)
        np.testing.assert_allclose(host(change.actuator_state_dot), 0.0)
        adjoint = record.vjp(change)
        np.testing.assert_allclose(host(adjoint.state.actuator_state), 1.0)
    # Only the partitioned step feeds the new velocity into q for Euler.
    explicit = smx.ExplicitRungeKutta(stages=(), weights=(1.0,))
    for method, dq, dv in (
        (explicit, 0.0, 0.01),
        (smx.SemiImplicitEuler(), 0.0001, 0.01),
        (midpoint(), 0.00005, 0.0075),
    ):
        solver = run.integrator(method, dt=0.01)
        step = solver.query("step", wrt=("state",))
        y, linear = step.linearize(p, x, u)
        with linear:
            dy = linear.jvp(state=x.tangent(actuator_state=seed))
            grad = linear.vjp(y.tangent(q=seed, v=seed))
            np.testing.assert_allclose(host(dy.q), dq)
            np.testing.assert_allclose(host(dy.v), dv)
            np.testing.assert_allclose(host(grad.state.actuator_state), dq + dv)
            np.testing.assert_allclose(host(grad.state.v), 1.01)


def check_forward_dynamics_derivatives(
    run: ModelRuntime,
    host: Callable[[Any], np.ndarray],
    *,
    derivative_mode: str = "mixed",
) -> None:
    """Check solve derivatives against differences of independently assembled terms.

    Args:
        run: Two double precision worlds of a rod model.
        host: Copy a native array to the host.
        derivative_mode: Differentiate the residual or the explicit elimination.

    Returns:
        None. Verify the implicit residual, transpose and shared load reduction.
    """
    model = run.models[0]
    array = run.import_arrays
    rng = np.random.default_rng(42)
    shape = (2, model.num_generalized_velocities)
    link = model.spec.root
    length = model.parameters[link].length
    params = run.parameters()
    lengths = np.array([0.15, 0.23])
    p = params.at[link].set(length=array(lengths))
    configuration = run.retract_configuration(
        run.state(p).q, array(rng.normal(0, 0.1, shape))
    )
    v = rng.normal(0, 0.2, shape)
    x = run.state(p, q=configuration, v=array(v))
    q = host(configuration)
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


def check_straight_rod_jacobian(
    prepare: Callable[[sm.Model], ModelRuntime], host: Callable[[Any], np.ndarray]
) -> None:
    """Check the zero curvature tip Jacobian and the corresponding pose variation.

    Args:
        prepare: Bind a single double precision world.
        host: Read results on the host.
    """
    model = bending_rod(rolling=False)
    link = model.spec.root
    run = prepare(model)
    params = run.parameters()
    v = run.import_arrays(np.ones((1, 1)))
    state = run.state(params, v=v)
    jac = host(run.jacobian(params, state, link.tip))
    _, variation = run.query("forward_kinematics", wrt=("state",), modes=("jvp",)).jvp(
        params, state, link.tip, tangents={"state": state.tangent(q=v)}
    )
    np.testing.assert_allclose(host(variation)[0, :3, 3], jac[0, 3:, 0], atol=1.0e-12)
    np.testing.assert_allclose(
        jac[0, :, 0], [0, 0, 0.15, 0, 0.15**2 / 2, 0], atol=1.0e-12
    )
