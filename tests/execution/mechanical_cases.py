"""Independent mechanical reference checks shared across execution backends."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from soromox import DynamicsTerms, ModelRuntime, NumericalError
from soromox import model as sm
from soromox.execution import StatusCode
from tests.cases.mechanisms import Arm, compliant_arm, filtered_flexor, rotary_stage
from tests.cases.references import arm_at_rest

Prepare = Callable[[sm.Model], ModelRuntime]
ArrayFactory = Callable[[Any], Any]
ToHost = Callable[[Any], np.ndarray]


def _check_terms(
    run: ModelRuntime, params: Any, state: Any, array: ArrayFactory, host: ToHost
) -> None:
    """Compare the named terms and recover a known acceleration.

    Args:
        run: Two homogeneous worlds.
        params: Physical operands for the model.
        state: Nonzero configuration and velocity.
        array: Create native arrays in runtime precision.
        host: Read results on the host.

    Returns:
        None. Check the complete equation and each term independently.
    """
    terms = run.dynamics_terms(params, state)
    assert isinstance(terms, DynamicsTerms)
    for name in ("inertia_matrix", "coriolis_force", "gravity_force", "passive_force"):
        np.testing.assert_allclose(
            host(getattr(terms, name)), host(run.query(name)(params, state)), atol=1e-11
        )
    matrix = host(terms.inertia_matrix)
    assert matrix.shape == (2, 2, 2)
    acceleration = np.array([[0.6, -0.7]])
    expected = (
        matrix @ acceleration[0]
        + host(terms.coriolis_force)
        + host(terms.gravity_force)
        + host(terms.passive_force)
    )
    effort = run.query("inverse_dynamics")(
        params, state, acceleration=array(acceleration)
    )
    np.testing.assert_allclose(host(effort), expected, atol=1e-11)
    recovered = run.query("forward_dynamics")(params, state, external_force=effort)
    np.testing.assert_allclose(
        host(recovered), np.repeat(acceleration, 2, axis=0), atol=1e-10
    )
    with pytest.raises(ValueError, match="external_force"):
        run.forward_dynamics(params, state, external_force=array([[0.0]]))
    with pytest.raises(ValueError, match="acceleration"):
        run.inverse_dynamics(params, state, array([[0.0]]))
    with pytest.raises(TypeError, match="acceleration"):
        run.query("inverse_dynamics")(params, state)


def check_arm(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Check inertias, moments, joint sides and zero-width controls.

    Args:
        prepare: Bind the model to two double precision worlds.
        array: Copy host values to the selected backend.
        host: Read a native result as a NumPy array.

    Returns:
        None. Assert the reference values for both worlds.
    """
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
    np.testing.assert_allclose(host(run.inertia_matrix(p, x))[0], expected, atol=1e-11)
    np.testing.assert_allclose(host(run.gravity_force(p, x))[0], -load)
    np.testing.assert_allclose(
        host(run.forward_dynamics(p, x, u))[0], np.linalg.solve(expected, load)
    )
    p = p.at[housing, collar].set(
        mass=array([[0.0, 0.0]]), inertia_com=array(np.zeros((1, 2, 3, 3)))
    )
    p = p.at[spec.links[1]].set(mass=array([0.7, 0.9]))
    result = run.forward_dynamics(p, x, u, external_force=array([[1.0, 0.0]]))
    np.testing.assert_allclose(
        host(result), arm_at_rest(Arm(), [0.7, 0.9], 1.0)[0], rtol=1e-10
    )
    q = np.array([[0.1, -0.4], [-0.2, 0.3]])
    v = np.array([[0.3, 0.1], [0.8, -0.2]])
    x = run.state(p, q=array(q), v=array(v))
    np.testing.assert_allclose(
        host(run.passive_force(p, x)), q * Arm().stiffness + v * Arm().damping
    )
    _check_terms(run, p, x, array, host)
    # Reverse the declared joint order to exercise the coordinate mapping.
    stiffness = np.array([[0.6, -0.1], [-0.1, 0.4]])
    damping = np.array([[0.03, 0.01], [0.01, 0.02]])
    rest = np.array([0.2, -0.1])
    shoulder, elbow = (replace(j, stiffness=0.0, damping=0.0) for j in spec.joints)
    graph = sm.ModelSpec(spec.root, root_joint=shoulder).attach(
        spec.links[1], parent=spec.root.tip, joint=elbow
    )
    springs = sm.JointImpedance(
        "coupled",
        joints=(elbow, shoulder),
        rest=rest,
        stiffness=stiffness,
        damping=damping,
    )
    coupled = prepare(graph.with_passive_elements(springs).build())
    params = coupled.parameters()
    state = coupled.state(params, q=array(q), v=array(v))
    expected_load = (q[:, ::-1] - rest) @ stiffness + v[:, ::-1] @ damping
    np.testing.assert_allclose(
        host(coupled.passive_force(params, state)),
        expected_load[:, ::-1],
    )
    # For the z/y arm only the shoulder inertia varies with elbow pitch.
    b = q[:, 1]
    derivative = -2 * np.array([0.7, 0.9]) * (0.5 + 0.2 * np.cos(b)) * 0.2 * np.sin(
        b
    ) - 0.04 * np.sin(b) * np.cos(b)
    bias = np.stack(
        [derivative * v[:, 0] * v[:, 1], -0.5 * derivative * v[:, 0] ** 2], axis=1
    )
    np.testing.assert_allclose(host(run.coriolis_force(p, x)), bias, atol=1e-11)
    jac = host(run.jacobian(p, x, spec.links[-1].tip))
    np.testing.assert_allclose(jac[:, 5, 1], -0.4 * np.cos(b), atol=1e-11)


def check_rotary_stage(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Check the second joint offset and tool motion about two parallel axes.

    Args:
        prepare: Bind the model to two double precision worlds.
        array: Copy host values to the selected backend.
        host: Read a native result as a NumPy array.

    Returns:
        None. Check the tool pose, spatial Jacobian and generalized inertia.
    """
    spec = rotary_stage()
    runtime = prepare(spec.build())
    params = runtime.parameters()
    # A quarter turn followed by its inverse keeps the tool orientation fixed.
    state = runtime.state(params, q=array([[0.0, 0.0], [np.pi / 2, -np.pi / 2]]))
    tool = spec.links[1].tip
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[:, :3, 3] = [[0.1, 0.2, 0.0], [-0.1, 0.0, 0.0]]
    np.testing.assert_allclose(
        host(runtime.forward_kinematics(params, state, tool)), poses, atol=1e-12
    )
    # Both axes contribute unit angular velocity. Linear velocity is z cross
    # the displacement from each joint to the tool.
    jacobians = np.zeros((2, 6, 2))
    jacobians[:, 2, :] = 1.0
    jacobians[0, 3:5, :] = [[-0.2, 0.0], [0.1, 0.1]]
    jacobians[1, 4, :] = [-0.1, 0.1]
    np.testing.assert_allclose(
        host(runtime.jacobian(params, state, tool)), jacobians, atol=1e-12
    )
    # The turntable spins at v0 + v1 and its center travels at 0.2 * v0.
    inertia = np.array([[0.04 + 0.5 * 0.2**2 + 0.004, 0.004], [0.004, 0.004]])
    np.testing.assert_allclose(
        host(runtime.inertia_matrix(params, state)), [inertia, inertia], atol=1e-12
    )


def check_rod(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Check constant curvature quadrature, attached mass and sampled poses.

    Args:
        prepare: Bind the model to two double precision worlds.
        array: Copy host values to the selected backend.
        host: Read a native result as a NumPy array.

    Returns:
        None. Assert the reference values for both worlds.
    """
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
    np.testing.assert_allclose(host(run.gravity_force(p, x)), -gravity, rtol=1e-10)
    np.testing.assert_allclose(host(run.inertia_matrix(p, x)), inertia, rtol=1e-10)
    np.testing.assert_allclose(
        host(run.forward_dynamics(p, x)), gravity / inertia, rtol=1e-10
    )
    zero = array([[0.0]])
    hold = run.inverse_dynamics(p, x, zero)
    np.testing.assert_allclose(host(hold), -gravity, rtol=1e-10)
    np.testing.assert_allclose(
        host(run.forward_dynamics(p, x, external_force=hold)), 0, atol=1e-10
    )
    coords = link.frame(s=(s, L))
    jac = host(run.jacobian(p, x, coords))
    np.testing.assert_allclose(jac[:, 5, 0], -(np.array([s, L]) ** 2) / 2)
    x = run.state(p, q=array([[0.8], [1.2]]))
    target = link.frame(fraction=[[0.0, 0.5, 1.0]])
    # Bending about local y uses the second moment of area about that axis.
    stiffness = L * 2e6 * (0.012 * 0.008**3 / 12)
    np.testing.assert_allclose(
        host(run.passive_force(p, x)), stiffness * np.array([[0.8], [1.2]])
    )
    poses = host(run.query("forward_kinematics")(p, x, target=target))
    k = np.array([[0.8], [1.2]])
    angle = k * np.array([0, 0.1, 0.2])
    np.testing.assert_allclose(poses[:, :, 0, 3], np.sin(angle) / k, atol=1e-12)
    np.testing.assert_allclose(poses[:, :, 2, 3], (np.cos(angle) - 1) / k, atol=1e-12)
    offset = link.tip.offset(sm.Transform((0.01, 0.003, 0.02)))
    J = host(run.jacobian(p, x, target=offset))
    eps = 1e-5

    def xyz(q: np.ndarray) -> np.ndarray:
        """Evaluate the offset tip for the finite difference check.

        Args:
            q: Two curvature values in inverse meters, shape ``(2, 1)``.

        Returns:
            World positions in meters, shape ``(2, 3)``.
        """
        return host(run.forward_kinematics(p, run.state(p, q=array(q)), offset))[
            :, :3, 3
        ]

    np.testing.assert_allclose(
        J[:, 3:, 0], (xyz(k + eps) - xyz(k - eps)) / (2 * eps), atol=1e-9
    )


def check_singular(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Keep a failed world isolated from its neighbor.

    Args:
        prepare: Bind the model to two double precision worlds.
        array: Copy host values to the selected backend.
        host: Read a native result as a NumPy array.

    Returns:
        None. Assert the reference values for both worlds.
    """
    spec = filtered_flexor().with_actuators()
    run = prepare(spec.build(spatial_discretization=sm.GVS.legendre(order=0)))
    p = run.parameters().at[spec.root].set(density=array([1050.0, 0.0]))
    x = run.state(p)
    a, status = run.forward_dynamics(p, x, errors="return")
    assert np.isfinite(host(a)[0]).all()
    assert np.isnan(host(a)[1]).all()
    np.testing.assert_array_equal(host(status.code), [0, StatusCode.SINGULAR])
    # A singular inertia is a valid result until a solve is requested.
    terms = run.dynamics_terms(p, x)
    np.testing.assert_array_equal(host(terms.inertia_matrix)[1], 0)
    invalid = p.at[spec.root].set(density=array([1050.0, -1.0]))
    terms, diagnostics = run.dynamics_terms(invalid, x, errors="return")
    np.testing.assert_array_equal(host(diagnostics.code), [0, StatusCode.INVALID_INPUT])
    for field in ("inertia_matrix", "coriolis_force", "gravity_force", "passive_force"):
        result = host(getattr(terms, field))
        assert np.isfinite(result[0]).all() and np.isnan(result[1]).all()
    with pytest.raises(NumericalError, match="world 1"):
        status.raise_if_failed()
    with pytest.raises(NumericalError):
        run.forward_dynamics(p, x)
