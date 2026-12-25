"""Independent mechanical reference checks shared across execution backends."""

import numpy as np
import pytest

from soromox import NumericalError
from soromox import model as sm
from soromox.execution import StatusCode
from tests.cases.mechanisms import Arm, compliant_arm, filtered_flexor
from tests.cases.references import arm_at_rest


def check_arm(prepare, array, host):
    """Check inertias, moments, joint sides and zero-width controls."""
    spec = compliant_arm()
    elbow = spec.joints[1]
    housing = sm.InertiaSpec(
        "housing",
        elbow.parent_anchor,
        0.12,
        com=(-0.01, 0, 0),
        inertia_com=sm.diagonal_inertia(3e-5, 4e-5, 4e-5),
    )
    collar = sm.InertiaSpec(
        "collar",
        elbow.child_anchor,
        0.08,
        com=(0.02, 0, 0),
        inertia_com=sm.diagonal_inertia(1e-5, 2e-5, 2e-5),
    )
    run = prepare(spec.with_inertias(housing, collar).build())
    p = run.parameters()
    x = run.state(p)
    u = run.control()
    assert u.u.shape == (2, 0)
    expected = np.diag(
        [
            0.5245 + 0.12 * 0.49**2 + 4e-5 + 0.08 * 0.52**2 + 2e-5,
            0.052 + 0.08 * 0.02**2 + 2e-5,
        ]
    )
    load = np.array([0.0, 9.81 * (0.8 * 0.2 + 0.08 * 0.02)])
    np.testing.assert_allclose(host(run.inertia(p, x))[0], expected, atol=1e-11)
    np.testing.assert_allclose(host(run.gravity(p, x))[0], load)
    np.testing.assert_allclose(
        host(run.forward_dynamics(p, x, u))[0], np.linalg.solve(expected, load)
    )
    p = p.at[housing, collar].set(
        mass=array([[0.0, 0.0]]), inertia_com=array(np.zeros((1, 2, 3, 3)))
    )
    p = p.at[spec.links[1]].set(mass=array([0.7, 0.9]))
    result = run.forward_dynamics(p, x, u, tau=array([[1.0, 0.0]]))
    np.testing.assert_allclose(
        host(result), arm_at_rest(Arm(), [0.7, 0.9], 1.0)[0], rtol=1e-10
    )
    q = np.array([[0.1, -0.4], [-0.2, 0.3]])
    v = np.array([[0.3, 0.1], [0.8, -0.2]])
    x = run.state(p, q=array(q), v=array(v))
    np.testing.assert_allclose(
        host(run.joint_impedance(p, x)), -q * Arm().stiffness - v * Arm().damping
    )
    # For the z/y arm only the shoulder inertia varies with elbow pitch.
    b = q[:, 1]
    derivative = -2 * np.array([0.7, 0.9]) * (0.5 + 0.2 * np.cos(b)) * 0.2 * np.sin(
        b
    ) - 0.04 * np.sin(b) * np.cos(b)
    bias = np.stack(
        [derivative * v[:, 0] * v[:, 1], -0.5 * derivative * v[:, 0] ** 2], axis=1
    )
    np.testing.assert_allclose(host(run.bias(p, x)), bias, atol=1e-11)
    jac = host(run.jacobian(p, x, spec.links[-1].tip))
    np.testing.assert_allclose(jac[:, 5, 1], -0.4 * np.cos(b), atol=1e-11)


def check_rod(prepare, array, host):
    """Check constant curvature quadrature, attached mass and sampled poses."""
    spec = filtered_flexor().with_actuators()
    link = spec.root
    s = 0.075
    sensor = sm.InertiaSpec(
        "sensor",
        link.frame(s=s),
        0.05,
        inertia_com=sm.diagonal_inertia(1e-5, 2e-5, 2e-5),
    )
    bend = sm.GVS.legendre(order=0, strain_components=("kappa_y",))
    run = prepare(spec.with_inertias(sensor).build(spatial_discretization=bend))
    p = run.parameters()
    x = run.state(p)
    L = 0.2
    rhoA = 1050 * 0.012 * 0.008
    inertia = (
        rhoA * (L**5 / 20 + 0.008**2 / 12 * L**3 / 3) + 0.05 * s**4 / 4 + 2e-5 * s**2
    )
    gravity = 9.81 * (rhoA * L**3 / 6 + 0.05 * s**2 / 2)
    np.testing.assert_allclose(host(run.gravity(p, x)), gravity, rtol=1e-10)
    np.testing.assert_allclose(host(run.inertia(p, x)), inertia, rtol=1e-10)
    np.testing.assert_allclose(
        host(run.forward_dynamics(p, x)), gravity / inertia, rtol=1e-10
    )
    coords = link.frame(s=(s, L))
    jac = host(run.jacobian(p, x, coords))
    np.testing.assert_allclose(jac[:, 5, 0], -(np.array([s, L]) ** 2) / 2)
    x = run.state(p, q=array([[0.8], [1.2]]))
    target = link.frame(fraction=[[0.0, 0.5, 1.0]])
    poses = host(run.forward_kinematics(p, x, target))
    k = np.array([[0.8], [1.2]])
    angle = k * np.array([0, 0.1, 0.2])
    np.testing.assert_allclose(poses[:, :, 0, 3], np.sin(angle) / k, atol=1e-12)
    np.testing.assert_allclose(poses[:, :, 2, 3], (np.cos(angle) - 1) / k, atol=1e-12)
    offset = link.tip.offset(sm.Transform((0.01, 0.003, 0.02)))
    J = host(run.jacobian(p, x, offset))
    eps = 1e-5

    def xyz(q):
        return host(run.forward_kinematics(p, run.state(p, q=array(q)), offset))[
            :, :3, 3
        ]

    np.testing.assert_allclose(
        J[:, 3:, 0], (xyz(k + eps) - xyz(k - eps)) / (2 * eps), atol=1e-9
    )


def check_singular(prepare, array, host):
    """Keep a failed world isolated from its neighbor."""
    spec = filtered_flexor().with_actuators()
    run = prepare(spec.build(spatial_discretization=sm.GVS.legendre(order=0)))
    p = run.parameters().at[spec.root].set(density=array([1050.0, 0.0]))
    x = run.state(p)
    a, status = run.forward_dynamics(p, x, errors="return")
    assert np.isfinite(host(a)[0]).all()
    assert np.isnan(host(a)[1]).all()
    np.testing.assert_array_equal(host(status.code), [0, StatusCode.SINGULAR])
    with pytest.raises(NumericalError, match="world 1"):
        status.raise_if_failed()
    with pytest.raises(NumericalError):
        run.forward_dynamics(p, x)
