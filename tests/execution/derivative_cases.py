"""Check recorded products against closed form dynamics and virtual work."""

import numpy as np
import pytest

import soromox as smx
from soromox import model as sm
from tests.cases.mechanisms import compliant_arm, filtered_flexor


def check_products(prepare, array, host):
    """Compare products on the articulated and tendon examples.

    Args:
        prepare: Bind two worlds in float64.
        array: Native array constructor.
        host: Convert to NumPy.
    """
    model = compliant_arm().build()
    run = prepare(model)
    link = model.spec.links[1]
    mass = model.parameters[link].mass
    p = run.parameters().at[link].set(mass=array([0.7, 0.9]))
    x = run.state(p)
    direction = p.tangent({mass: array([1.0, 1.0])})
    op = run.query("forward_dynamics", wrt=(mass,))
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
        run.query("forward_dynamics", derivatives="analytic")
    if run.backend == "warp":
        with pytest.raises(smx.UnsupportedQueryError):
            run.query("forward_dynamics", derivatives="autodiff")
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
    step = run.integrator(smx.RK4(), dt=0.0001).query("step", wrt=("state", density))
    y, linear = step.linearize(p, x, u)
    with linear:
        dy = linear.jvp(state=x.tangent(q=array([[1.0], [1.0]])))
        grad = linear.vjp(y.tangent(v=array([[1.0], [1.0]])))
        np.testing.assert_allclose(host(dy.v), -0.02851443, rtol=2e-6)
        np.testing.assert_allclose(host(grad.state.q), host(dy.v), rtol=1e-9)
        np.testing.assert_allclose(
            host(grad.params[model.spec.root].density), 2 * 4.55013874e-7, rtol=1e-6
        )
