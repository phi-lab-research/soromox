"""Independent mechanical reference checks shared across execution backends."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from soromox import (
    DynamicsTerms,
    LinearlyImplicitEuler,
    ModelRuntime,
    NumericalError,
    SemiImplicitEuler,
)
from soromox import model as sm
from soromox.execution import StatusCode, UnsupportedQueryError
from soromox.execution.status import OPERATION_IDS
from tests.cases.mechanisms import (
    Arm,
    CosineBasis,
    bending_rod,
    compliant_arm,
    filtered_flexor,
    floating_rod_with_payload,
    mixed_tree,
    rod_with_rigid_spacer,
    rotary_stage,
    serial_model,
    uniform_rod,
)
from tests.cases.references import arm_at_rest, pinned_rod_inertia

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
    prescribed = run.import_arrays(np.array([[0.3, -0.7], [0.2, 0.6]]))
    np.testing.assert_allclose(
        host(run.inertia_product(params, state, prescribed)),
        np.einsum("wij,wj->wi", matrix, host(prescribed)),
        atol=1.0e-10,
    )
    invalid = array([[0.1, 0.4], [np.nan, -0.2]])
    for name in ("inertia_product", "inverse_dynamics"):
        _, status = run.query(name)(
            params, state, acceleration=invalid, errors="return"
        )
        np.testing.assert_array_equal(host(status.code), [0, StatusCode.INVALID_INPUT])
        assert host(status.operation)[1] == OPERATION_IDS[name]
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
    springs = sm.CoordinateImpedance(
        "coupled",
        coordinates=(elbow.coordinate(), shoulder.coordinate()),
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


def check_compound_screw(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Check an axial slide and screw against the exact spatial columns.

    Args:
        prepare: Bind two worlds with distinct signed pitches.
        array: Copy inputs to the backend.
        host: Copy outputs to NumPy.
    """
    screw = sm.JointSpec.screw(
        "lead", axis=(0, 0, 1), pitch=0.03, armature=0.04, initial_position=0.2
    )
    slide = sm.JointSpec.prismatic(
        "slide", axis=(0, 0, 1), stiffness=2.0, damping=0.5, initial_velocity=0.1
    )
    mount = sm.JointSpec.compound("mount", motions=(screw, slide))
    lead = mount.coordinate(motion=screw)
    travel = mount.coordinate(motion=slide)
    body = sm.LinkSpec(
        "body", mass=2.0, com=(0, 0, 0), inertia_com=sm.diagonal_inertia(0.1, 0.1, 0.12)
    )
    drive = sm.ActuatorSpec(
        "motor",
        transmission=sm.FixedRatioTransmission(travel, gear=-2.0),
        model=sm.DirectEffort(),
    )
    model = sm.ModelSpec(body, root_joint=mount, actuators=(drive,)).build()
    run = prepare(model)
    pitch = np.array([-0.04, 0.03])
    params = run.parameters().at[lead].set(pitch=array(pitch))
    state = run.state(params).at[travel].set(q=array([[0.02], [0.01]]))
    np.testing.assert_allclose(host(params.joint_pitch), pitch[:, None])
    np.testing.assert_allclose(host(params[lead, travel].stiffness), [[0, 2]])
    np.testing.assert_allclose(host(state[travel, lead].q), [[0.02, 0.2], [0.01, 0.2]])
    np.testing.assert_allclose(host(state[travel].v), [[0.1], [0.1]])
    with pytest.raises(ValueError, match="overlapping"):
        _ = state[mount, lead].q
    joint_pose = host(run.forward_kinematics(params, state, mount.child_anchor))
    np.testing.assert_allclose(joint_pose[:, 2, 3], 0.2 * pitch + [0.02, 0.01])
    np.testing.assert_allclose(joint_pose[:, 1, 0], np.sin(0.2))
    jacobian = np.zeros((2, 6, 2))
    jacobian[:, 2, 0] = 1
    jacobian[:, 5, 0] = pitch
    jacobian[:, 5, 1] = 1
    np.testing.assert_allclose(
        host(run.jacobian(params, state, body.base)), jacobian, atol=1e-12
    )
    mass = 2 * jacobian[:, 5, :, None] * jacobian[:, 5, None, :]
    mass[:, 0, 0] += 0.16
    terms = run.dynamics_terms(params, state)
    np.testing.assert_allclose(host(terms.inertia_matrix), mass, atol=1e-12)
    np.testing.assert_allclose(host(terms.gravity_force), 19.62 * jacobian[:, 5])
    np.testing.assert_allclose(host(terms.passive_force), [[0, 0.09], [0, 0.07]])
    control = run.control(motor=array([[0.5], [1.0]]))
    effort = np.array([[0, -1], [0, -2]])
    np.testing.assert_allclose(
        host(run.actuation_force(params, state, control)), effort
    )
    rhs = effort - host(terms.gravity_force) - host(terms.passive_force)
    np.testing.assert_allclose(
        host(run.forward_dynamics(params, state, control)),
        np.linalg.solve(mass, rhs[..., None])[..., 0],
        atol=1e-10,
    )
    _check_terms(run, params, state, array, host)
    # Moving the slide perpendicular to the screw creates a radial lever arm.
    radial = params.at[travel].set(axis=array([[1.0, 0.0, 0.0]]))
    mass[:, 0, 0] += 2.0 * host(state[travel].q)[:, 0] ** 2
    mass[:, 0, 1] = mass[:, 1, 0] = 0.0
    np.testing.assert_allclose(
        host(run.inertia_matrix(radial, state)), mass, atol=1e-12
    )


def check_screw_derivatives(
    prepare: Prepare, array: ArrayFactory, host: ToHost
) -> None:
    """Compare a vertical screw with the derivative of its scalar force balance.

    Args:
        prepare: Create two lead screws with opposite signed pitch.
        array: Convert control values to native arrays.
        host: Copy results to NumPy.
    """
    screw = sm.JointSpec.screw("lead", axis=(0, 0, 1), pitch=0.03)
    payload = sm.LinkSpec(
        "payload",
        mass=2.0,
        com=(0, 0, 0),
        inertia_com=sm.diagonal_inertia(0.1, 0.1, 0.1),
    )
    model = sm.ModelSpec(payload, root_joint=screw).build()
    run = prepare(model)
    lead = screw.coordinate()
    pitch = np.array([0.025, -0.04])
    params = run.parameters().at[lead].set(pitch=array(pitch))
    state = run.state(params, q=array([[0.4], [-0.2]]))
    ref = model.parameters[lead].pitch
    alias = model.parameters[screw].pitch
    with pytest.raises(ValueError, match="Duplicate derivative input"):
        run.query("forward_dynamics", wrt=(ref, alias))
    with pytest.raises(ValueError, match="Duplicate parameter direction"):
        params.tangent({ref: array([1.0, 1.0]), alias: array([2.0, 2.0])})
    with pytest.raises(ValueError, match="Duplicate parameter direction"):
        params.tangent(
            {
                model.parameters[screw,].pitch: array([[1.0], [1.0]]),
                ref: array([2.0, 2.0]),
            }
        )
    inertia = 0.1 + 2 * pitch**2
    expected = -19.62 * (0.1 - 2 * pitch**2) / inertia**2
    for mode in ("mixed", "autodiff"):
        op = run.query("forward_dynamics", wrt=(ref,), derivative_mode=mode)
        value, linear = op.linearize(params, state)
        np.testing.assert_allclose(host(value)[:, 0], -19.62 * pitch / inertia)
        with linear:
            direction = params.tangent({ref: array([1.0, 1.0])})
            np.testing.assert_allclose(
                host(linear.jvp(params=direction))[:, 0], expected
            )
            gradients = linear.vjp(array([[1.0], [1.0]]))
            np.testing.assert_allclose(host(gradients.params[lead].pitch), expected)


def check_redundant_motions(
    prepare: Prepare, array: ArrayFactory, host: ToHost
) -> None:
    """Report a singular wrist only in the world with coincident axes.

    Args:
        prepare: Bind two instances of a universal joint.
        array: Import per-world axes.
        host: Read native status and acceleration arrays.
    """
    yaw = sm.JointSpec.revolute("yaw", axis=(0, 0, 1))
    tilt = sm.JointSpec.revolute("tilt", axis=(0, 1, 0))
    wrist = sm.JointSpec.compound("wrist", motions=(yaw, tilt))
    body = sm.LinkSpec(
        "payload",
        mass=1.0,
        com=(0, 0, 0),
        inertia_com=sm.diagonal_inertia(1.0, 1.0, 1.0),
    )
    run = prepare(sm.ModelSpec(body, root_joint=wrist).build())
    params = (
        run.parameters()
        .at[wrist.coordinate(motion=tilt)]
        .set(axis=array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    )
    acceleration, status = run.forward_dynamics(
        params, run.state(params), errors="return"
    )
    np.testing.assert_array_equal(host(status.code), [0, StatusCode.SINGULAR])
    assert np.isfinite(host(acceleration)[0]).all()
    assert np.isnan(host(acceleration)[1]).all()


def check_compound_pivots(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Compare ordered joint pivots to an expanded massless chain.

    Args:
        prepare: Create two worlds with a shared model.
        array: Convert physical state to native arrays.
        host: Copy results for comparison.
    """
    a = sm.Transform(xyz=(0.04, 0, 0), rpy=(0.1, 0.0, 0.0))
    b = sm.Transform(xyz=(0, 0.05, 0), rpy=(0, -0.3, 0))
    yaw = sm.JointSpec.revolute("yaw", axis=(0, 0, 1), parent_xform=a, child_xform=a)
    tilt = sm.JointSpec.revolute("tilt", axis=(0, 1, 0), parent_xform=b, child_xform=b)
    parent = sm.Transform(xyz=(0.2, 0, 0))
    child = sm.Transform(xyz=(0, 0, 0.03))
    joint = sm.JointSpec.compound(
        "wrist", motions=(yaw, tilt), parent_xform=parent, child_xform=child
    )
    body = sm.LinkSpec(
        "payload",
        mass=0.6,
        com=(0.05, 0, 0),
        inertia_com=sm.diagonal_inertia(0.01, 0.01, 0.01),
    )
    yoke = sm.LinkSpec(
        "yoke", mass=0.0, com=(0, 0, 0), inertia_com=sm.diagonal_inertia(0, 0, 0)
    )
    expanded = sm.ModelSpec(
        yoke, root_joint=replace(yaw, parent_xform=parent @ a)
    ).attach(body, parent=yoke.base, joint=replace(tilt, child_xform=child @ b))
    results = []
    for spec in (expanded, sm.ModelSpec(body, root_joint=joint)):
        run = prepare(spec.build())
        params = run.parameters()
        state = run.state(
            params,
            q=array([[0.1, 0.4], [-0.2, 0.3]]),
            v=array([[0.8, -0.4], [-0.6, 0.5]]),
        )
        terms = run.dynamics_terms(params, state)
        results.append(
            [
                host(x)
                for x in (
                    run.forward_kinematics(params, state, body.base),
                    run.jacobian(params, state, body.base),
                    terms.inertia_matrix,
                    terms.coriolis_force,
                    terms.gravity_force,
                    run.forward_dynamics(params, state),
                )
            ]
        )
    for expected, actual in zip(*results, strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-10)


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
    assert host(status.operation)[1] == OPERATION_IDS["forward_dynamics"]
    # A singular inertia is a valid result until a solve is requested.
    terms = run.dynamics_terms(p, x)
    np.testing.assert_array_equal(host(terms.inertia_matrix)[1], 0)
    invalid = p.at[spec.root].set(density=array([1050.0, -1.0]))
    terms, diagnostics = run.dynamics_terms(invalid, x, errors="return")
    np.testing.assert_array_equal(host(diagnostics.code), [0, StatusCode.INVALID_INPUT])
    assert host(diagnostics.operation)[1] == OPERATION_IDS["dynamics_terms"]
    prescribed = array(np.zeros((1, x.v.shape[1])))
    _, inverse_status = run.inverse_dynamics(invalid, x, prescribed, errors="return")
    assert host(inverse_status.operation)[1] == OPERATION_IDS["inverse_dynamics"]
    for field in ("inertia_matrix", "coriolis_force", "gravity_force", "passive_force"):
        result = host(getattr(terms, field))
        assert np.isfinite(result[0]).all() and np.isnan(result[1]).all()
    with pytest.raises(NumericalError, match="world 1"):
        status.raise_if_failed()
    with pytest.raises(NumericalError):
        run.forward_dynamics(p, x)


def check_metric_frames(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Compare shared metric poses and Jacobians with fractional queries.

    Args:
        prepare: Bind two double precision worlds.
        array: Copy input fields to the backend.
        host: Read a native result as a NumPy array.
    """
    spec = filtered_flexor().with_actuators()
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(order=3, strain_components=("kappa_y",))
    )
    run = prepare(model)
    params = run.parameters()
    state = run.state(
        params, q=array(np.array([[0.8, -0.4, 0.2, 0.1], [1.2, -0.3, 0.1, -0.5]]))
    )
    samples = np.array([[0.18, 0.04, 0.0, 0.18, 0.2], [0.12, 0.02, 0.14, 0.12, 0.09]])
    offset = (0.003, 0.004)
    metric = spec.root.frame(s=samples.tolist(), offset_yz=offset)
    for lengths in (np.array([0.2, 0.3]), np.array([0.36, 0.16])):
        updated = params.at[spec.root].set(length=array(lengths))
        fractions = spec.root.frame(
            fraction=(samples / lengths[:, None]).tolist(), offset_yz=offset
        )
        for query in (run.forward_kinematics, run.jacobian):
            np.testing.assert_allclose(
                host(query(updated, state, metric)),
                host(query(updated, state, fractions)),
                atol=1e-12,
                rtol=1e-11,
            )
    short = params.at[spec.root].set(length=array(np.array([0.15, 0.3])))
    _, status = run.forward_kinematics(short, state, metric, errors="return")
    np.testing.assert_array_equal(host(status.code) != 0, [True, False])


def check_serial_frames(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Check the spatial Jacobian across cell, hinge and slide boundaries.

    Args:
        prepare: Bind the model in two worlds.
        array: Upload numeric inputs.
        host: Read native outputs.

    Returns:
        None. Compare velocity maps with pose differences and verify anchors.
    """
    model = serial_model()
    runtime = prepare(model)
    params = runtime.parameters()
    q = np.array(
        [
            [1.0, -0.3, 0.2, 2.0, 1.0, 0.4, -2.0, 0.01],
            [-1.0, 0.7, 0.3, 1.0, -2.0, 1.4, 2.0, 0.02],
        ]
    )
    v = np.arange(1.0, 9.0) / 8
    target = model.spec.links[-1].tip

    def pose(value: np.ndarray) -> np.ndarray:
        """Locate the moving tool.

        Args:
            value: Configuration rows.

        Returns:
            World transforms.
        """
        return host(
            runtime.forward_kinematics(
                params, runtime.state(params, q=array(value)), target
            )
        )

    state = runtime.state(params, q=array(q))
    jac = host(runtime.jacobian(params, state, target))
    assert jac.shape == (2, 6, 8)
    h = 1.0e-6
    change = (pose(q + h * v) - pose(q - h * v)) / (2 * h)
    rotation = pose(q)[:, :3, :3]
    spin = change[:, :3, :3] @ rotation.transpose(0, 2, 1)
    np.testing.assert_allclose(jac[:, :3] @ v, spin[:, [2, 0, 1], [1, 2, 0]], atol=2e-8)
    np.testing.assert_allclose(jac[:, 3:] @ v, change[:, :3, 3], atol=2e-8)
    np.testing.assert_allclose(jac[:, 3:, 7], rotation[:, :, 0], atol=1e-12)
    hinge = model.spec.joints[1]
    parent = host(runtime.forward_kinematics(params, state, hinge.parent_anchor))
    child = host(runtime.forward_kinematics(params, state, hinge.child_anchor))
    np.testing.assert_allclose(parent[:, :3, 3], child[:, :3, 3], atol=1e-12)
    np.testing.assert_allclose(
        parent[:, :3, 3],
        (
            host(runtime.forward_kinematics(params, state, model.spec.root.tip))
            @ hinge.parent_xform.matrix
        )[:, :3, 3],
        atol=1e-12,
    )


def check_variable_strain(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Check a linear curvature field against direct integration of the tangent.

    Args:
        prepare: Bind the model in two worlds.
        array: Upload coordinates.
        host: Read native results.

    Returns:
        None. Check the midpoint, zero net tip rotation and lateral displacement.
    """
    spec = filtered_flexor().with_actuators()
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(
            order=1,
            strain_components=("kappa_z",),
            quadrature=sm.GaussLegendre(points=5, intervals=8),
        )
    )
    runtime = prepare(model)
    params = runtime.parameters()
    state = runtime.state(params, q=array([[0.0, 4.0]]))
    poses = host(
        runtime.forward_kinematics(
            params, state, spec.root.frame(fraction=((0.5, 1.0),))
        )
    )
    np.testing.assert_allclose(poses[0, 1, :3, :3], np.eye(3), atol=1e-12)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    for index, end in enumerate((0.5, 1.0)):
        fraction = (nodes + 1) * end / 2
        theta = 4 * spec.root.length * (fraction**2 - fraction)
        xy = (
            weights
            @ np.stack([np.cos(theta), np.sin(theta)], axis=1)
            * (end * spec.root.length / 2)
        )
        np.testing.assert_allclose(poses[0, index, :2, 3], xy, atol=2e-9)


def check_spatial_refinement(
    prepare: Prepare, array: ArrayFactory, host: ToHost
) -> None:
    """Compare noncommuting twists against an independent matrix ODE.

    Args:
        prepare: Bind the chain in two worlds.
        array: Upload coefficients.
        host: Retrieve poses.

    Returns:
        None. Require convergence when refining transport intervals.
    """
    spec = filtered_flexor().with_actuators()

    def rate(x: float, pose: np.ndarray) -> np.ndarray:
        """Evaluate the homogeneous transform derivative in link fractions.

        Args:
            x: Reference fraction.
            pose: Current transform.

        Returns:
            Right multiplied matrix derivative.
        """
        y = 3.0 + 4.0 * (2 * x - 1)
        z = -2.0 + 5.0 * (2 * x - 1)
        return (
            spec.root.length
            * pose
            @ np.array([[0, -z, y, 1], [z, 0, 0, 0], [-y, 0, 0, 0], [0, 0, 0, 0]])
        )

    reference = np.eye(4)
    step = 1 / 200
    for i in range(200):
        x = i * step
        a = rate(x, reference)
        b = rate(x + step / 2, reference + a * step / 2)
        c = rate(x + step / 2, reference + b * step / 2)
        d = rate(x + step, reference + c * step)
        reference += step * (a + 2 * b + 2 * c + d) / 6
    errors = []
    for count in (1, 6):
        basis = sm.GVS.legendre(
            order=1,
            strain_components=("kappa_y", "kappa_z"),
            quadrature=sm.GaussLegendre(points=3, intervals=count),
        )
        runtime = prepare(spec.build(spatial_discretization=basis))
        params = runtime.parameters()
        state = runtime.state(params, q=array([[3.0, 4.0, -2.0, 5.0]]))
        pose = host(runtime.forward_kinematics(params, state, spec.root.tip))[0]
        errors.append(np.linalg.norm(pose - reference))
    assert errors[1] < errors[0] / 500
    assert errors[1] < 1e-6


def check_rigid_backbone(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Check a welded backbone with no strain or joint coordinates.

    Args:
        prepare: Bind two worlds.
        array: Upload the two lengths.
        host: Retrieve world transforms.

    Returns:
        None. Check reference geometry and the empty column axis.
    """
    spec = filtered_flexor().with_actuators()
    runtime = prepare(spec.build(spatial_discretization=sm.GVS.rigid()))
    params = runtime.parameters().at[spec.root].set(length=array([0.2, 0.3]))
    state = runtime.state(params)
    target = spec.root.frame(fraction=0.5)
    pose = host(runtime.forward_kinematics(params, state, target))
    np.testing.assert_allclose(pose[:, 0, 3], [0.1, 0.15])
    assert runtime.jacobian(params, state, target).shape == (2, 6, 0)


def check_axial_modes(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Check quadratic extension modes against exact polynomial integrals.

    Args:
        prepare: Bind the model in two worlds.
        array: Upload state and parameters.
        host: Retrieve mechanical terms.

    Returns:
        None. Verify distributed mass, gravity, elasticity and length scaling.
    """
    rod = sm.LinkSpec(
        "elliptical",
        length=0.2,
        density=1000.0,
        material=sm.IsotropicMaterial(1.5e6, 0.4),
        cross_section=sm.CrossSection.elliptical(semi_major=0.01, semi_minor=0.005),
    )
    model = sm.ModelSpec(rod, gravity=(-9.81, 0.0, 0.0)).build(
        spatial_discretization=sm.GVS.legendre(order=2, strain_components=("sigma_x",))
    )
    runtime = prepare(model)
    lengths = np.array([0.15, 0.25])
    params = runtime.parameters().at[rod].set(length=array(lengths))
    q = np.array([[0.01, -0.02, 0.03]])
    state = runtime.state(params, q=array(q), v=array([[0.3, 0.4, -0.2]]))
    terms = runtime.dynamics_terms(params, state)
    # Integrals from 0 to x of P_k(2x-1) for k=0,1,2.
    primitives = np.array([[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [1.0, -3.0, 2.0]])
    powers = np.arange(1, 4)
    gram = primitives @ (1 / (1 + powers[:, None] + powers)) @ primitives.T
    area = np.pi * 0.01 * 0.005
    density = rod.density * area
    mass = density * lengths[:, None, None] ** 3 * gram
    gravity = 9.81 * density * lengths[:, None] ** 2 * (primitives @ (1 / (powers + 1)))
    elastic = (
        rod.material.young_modulus * area * lengths[:, None] * q / np.array([1, 3, 5])
    )
    np.testing.assert_allclose(host(terms.inertia_matrix), mass, atol=1e-13)
    np.testing.assert_allclose(host(terms.gravity_force), gravity, atol=1e-12)
    np.testing.assert_allclose(host(terms.coriolis_force), 0.0, atol=1e-12)
    np.testing.assert_allclose(host(terms.passive_force), elastic, atol=1e-11)


def check_rod_dynamics(
    run: ModelRuntime,
    host: Callable[[Any], np.ndarray],
    compile_solve: Callable | None = None,
) -> None:
    """Compare the selected forward solver with the assembled equation at nonzero speed.

    Args:
        run: Two double precision worlds of a rod model.
        host: Convert an array for comparison.
        compile_solve: Optional native JIT wrapper.

    Returns:
        None. Check acceleration and per-world residuals.
    """
    model = run.models[0]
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
    invalid = host(force).copy()
    invalid[1, 0] = np.nan
    _, invalid_status = solve(
        params, state, external_force=run.import_arrays(invalid), errors="return"
    )
    np.testing.assert_array_equal(
        host(invalid_status.code), [0, StatusCode.INVALID_INPUT]
    )
    assert host(invalid_status.operation)[1] == OPERATION_IDS["forward_dynamics"]


def check_constant_strain(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Compare a circular arc across a welded seam and two strain cells.

    Args:
        prepare: Create two worlds in double precision.
        array: Create an array on the selected device.
        host: Read results on the host.
    """
    results = []
    a, b = uniform_rod("a", 0.1), uniform_rod("b", 0.1)
    link = uniform_rod("tube", 0.2)
    for spec, tip, cells in [
        (sm.ModelSpec(a).attach(b, parent=a.tip), b.tip, 1),
        (sm.ModelSpec(link), link.tip, 2),
    ]:
        choice = sm.GVS.legendre(order=0, strain_components=("kappa_z",), cells=cells)
        run = prepare(spec.build(spatial_discretization=choice))
        params = run.parameters()
        state = run.state(params, q=array([[2.0, 2.0]]))
        pose = host(run.forward_kinematics(params, state, tip))
        np.testing.assert_allclose(
            pose[0, :2, 3], [np.sin(0.4) / 2, (1 - np.cos(0.4)) / 2], atol=1.0e-12
        )
        results.append(host(run.inertia_matrix(params, state)))
    np.testing.assert_allclose(*results, atol=1.0e-12)


def check_rigid_inertia(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Check material points and the inertia of one or two welded cylinders.

    Args:
        prepare: Create two worlds in double precision.
        array: Create an array on the selected device.
        host: Read results on the host.
    """
    link = uniform_rod("tube", 0.2)
    model = sm.ModelSpec(
        link, root_joint=sm.JointSpec.revolute("pin", axis=(0, 0, 1))
    ).build(spatial_discretization=sm.GVS.rigid())
    run = prepare(model)
    params = run.parameters()
    state = run.state(params)
    for length in (0.2, 0.3):
        params = params.at[link].set(length=array([length]))
        np.testing.assert_allclose(
            host(run.inertia_matrix(params, state)),
            pinned_rod_inertia(length),
            rtol=1.0e-10,
        )
        samples = host(
            run.forward_kinematics(
                params, state, link.frame(fraction=[[0.0, 0.5, 1.0]])
            )
        )
        np.testing.assert_allclose(samples[0, :, 0, 3], [0.0, length / 2, length])

    # Two welded rigid rods have the same inertia as one longer cylinder.
    a, b = uniform_rod("a", 0.1), uniform_rod("b", 0.1)
    spec = sm.ModelSpec(a, root_joint=sm.JointSpec.revolute("pin", axis=(0, 0, 1)))
    model = spec.attach(b, parent=a.tip).build(spatial_discretization=sm.GVS.rigid())
    run = prepare(model)
    params = run.parameters()
    state = run.state(params, v=array([[2.0]]))
    for lengths in ([0.1, 0.2], [0.3, 0.1]):
        params = params.at[b].set(length=array(lengths))
        length = np.asarray(lengths) + 0.1
        inertia = pinned_rod_inertia(length)
        np.testing.assert_allclose(
            host(run.inertia_matrix(params, state))[:, 0, 0], inertia
        )
        np.testing.assert_allclose(host(run.kinetic_energy(params, state)), 2 * inertia)


def check_planar_dynamics(prepare: Prepare, host: ToHost, *, rolling: bool) -> None:
    """Compare planar motion with spatial transport using the same solver.

    Args:
        prepare: Bind a single world with the requested forward solver.
        host: Read results on the host.
        rolling: Mount the rod on a revolute joint when true.
    """
    results = []
    for plane in ("xy", None):
        model = bending_rod(
            rolling=rolling,
            plane=plane,
            order=int(rolling),
            points=12 if rolling else 5,
        )
        link = model.spec.root
        run = prepare(model)
        array = run.import_arrays
        params = run.parameters()
        q = array(np.array([[0.45, 1.2, 0.6]] if rolling else [[0.0]]))
        v = array(np.array([[2.0, 0.0, 0.0]] if rolling else [[1.0]]))
        state = run.state(params, q=q, v=v)
        terms = run.dynamics_terms(params, state)
        inertia = host(terms.inertia_matrix)
        gravity = host(terms.gravity_force)
        coriolis = host(terms.coriolis_force)
        passive = host(terms.passive_force)
        acceleration = host(run.forward_dynamics(params, state))
        expected = np.linalg.solve(inertia[0], -(gravity + coriolis + passive)[0])
        np.testing.assert_allclose(acceleration[0], expected, atol=1e-10, rtol=1e-9)
        results.append((inertia, gravity, coriolis, passive, acceleration))
        if plane:
            assert "planar" in run.query("dynamics_terms").explain()["links"][0]["bend"]
            invalid = params.at[link].set(
                reference_strain=array(np.array([[0.1, 0, 0, 1, 0, 0]]))
            )
            with pytest.raises(NumericalError):
                run.forward_kinematics(invalid, state, link.tip)
            with pytest.raises(NumericalError):
                run.passive_force(invalid, state)
            with pytest.raises(NumericalError):
                run.forward_dynamics(invalid, state)
            if rolling:
                np.testing.assert_allclose(inertia[0, 0, 0], 3.38593e-6, rtol=2.0e-6)
                np.testing.assert_allclose(gravity[0, 0], 1.40308e-3, rtol=5.0e-6)
                np.testing.assert_allclose(
                    coriolis[0, 1:], [-4.39039e-6, 1.93764e-6], rtol=5.0e-6
                )
    for projected, spatial in zip(*results, strict=True):
        np.testing.assert_allclose(projected, spatial, atol=1.0e-12)

    if not rolling:
        _check_planar_fork(prepare, host)
        for payload in (False, True):
            _check_planar_chain(prepare, host, payload=payload)


def _planar_fork(plane: str | None) -> sm.Model:
    """Build an eccentric fork with a rigid spacer and an interior attachment.

    Args:
        plane: Use compact xy mechanics or its spatial embedding with None.

    Returns:
        Model with identical active strains in both representations.
    """
    root, spacer, second, third = [
        sm.LinkSpec(
            n,
            length=0.2,
            density=1000.0,
            material=sm.IsotropicMaterial(1.0e5, 0.3),
            cross_section=sm.CrossSection.circular(radius=0.02),
            strain_plane=plane,
        )
        for n in ("root", "spacer", "second", "third")
    ]
    plate = sm.InertiaSpec(
        "plate",
        root.frame(fraction=0.6),
        mass=0.035,
        com=(0.01, 0.02, 0.03),
        inertia_com=sm.diagonal_inertia(1e-5, 2e-5, 2e-5),
    )
    mount = sm.JointSpec.fixed(
        parent_xform=sm.Transform(xyz=(0.03, 0.01, 0), rpy=(0, 0, 0.5))
    )
    spec = (
        sm.ModelSpec(root, gravity=(2, -9.81, -0.7))
        .with_inertias(plate)
        .attach(spacer, parent=root.tip, joint=mount)
        .attach(second, parent=spacer.tip)
        .attach(third, parent=root.frame(fraction=0.52))
    )
    return spec.build(
        spatial_discretization={
            root: sm.GVS.legendre(
                order=1, strain_components=("kappa_z", "sigma_x", "sigma_y")
            ),
            spacer: sm.GVS.rigid(),
            second: sm.GVS.legendre(order=2, strain_components=("kappa_z",)),
            third: sm.GVS.legendre(order=0, strain_components=("kappa_z", "sigma_y")),
        }
    )


def _check_planar_fork(prepare: Prepare, host: ToHost) -> None:
    """Check motion transport through a rotated mount and two branches.

    Args:
        prepare: Bind one world with the selected solver.
        host: Copy accelerations to the host.
    """
    results = []
    for plane in ("xy", None):
        model = _planar_fork(plane)
        run = prepare(model)
        params = run.parameters()
        shape = (1, model.num_generalized_velocities)
        rng = np.random.default_rng(123)
        state = run.state(
            params,
            q=run.import_arrays(0.01 * rng.normal(size=shape)),
            v=run.import_arrays(rng.normal(size=shape)),
        )
        results.append(host(run.forward_dynamics(params, state)))
    np.testing.assert_allclose(*results, atol=1e-8, rtol=1e-9)


def _check_planar_chain(prepare: Prepare, host: ToHost, *, payload: bool) -> None:
    """Compare a chain with mixed basis orders and its spatial embedding.

    Args:
        prepare: Bind one world with the selected solver.
        host: Copy results to the host.
        payload: Give one block an additional site with an offset center of mass.
    """
    results = []
    for plane in ("xy", None):
        first, second = (
            sm.LinkSpec(
                name,
                length=0.15,
                density=1000.0,
                cross_section=sm.CrossSection.circular(radius=0.01),
                material=sm.IsotropicMaterial(1e6, 0.3),
                strain_plane=plane,
            )
            for name in ("first", "second")
        )
        spec = sm.ModelSpec(first, gravity=(1.0, -9.0, 2.0)).attach(
            second, parent=first.tip
        )
        if payload:
            spec = spec.with_inertias(
                sm.InertiaSpec(
                    "sensor",
                    second.frame(s=0.09),
                    0.04,
                    com=(0.01, -0.005, 0.02),
                    inertia_com=((4e-5, 0, 1e-6), (0, 5e-5, 2e-6), (1e-6, 2e-6, 6e-5)),
                )
            )
        model = spec.build(
            spatial_discretization={
                first: sm.GVS.legendre(order=0, strain_components=("kappa_z",)),
                second: sm.GVS.legendre(
                    order=1, strain_components=("kappa_z", "sigma_x")
                ),
            }
        )
        run = prepare(model)
        params = run.parameters()
        values = np.array([[0.3, -0.2, 0.1, 0.02, -0.01]])
        state = run.state(
            params, q=run.import_arrays(values), v=run.import_arrays(2 * values)
        )
        terms = run.dynamics_terms(params, state)
        results.append(
            tuple(
                host(x)
                for x in (
                    terms.inertia_matrix,
                    terms.coriolis_force,
                    terms.gravity_force,
                    run.forward_dynamics(params, state),
                    run.inverse_dynamics(params, state, state.v),
                )
            )
        )
    for planar, spatial in zip(*results, strict=True):
        np.testing.assert_allclose(planar, spatial, atol=1e-9, rtol=1e-9)


def check_branch_selection(prepare: Prepare, array: ArrayFactory, host: ToHost) -> None:
    """Check traversal order and a floating branch with noncontiguous columns.

    Args:
        prepare: Bind two worlds.
        array: Upload numeric inputs.
        host: Read native outputs.

    Returns:
        None. Verify bulk edits, sibling isolation and the full velocity map.
    """
    root = uniform_rod("root", 0.1)
    left = uniform_rod("left", 0.2)
    right = uniform_rod("right", 0.3)
    tip = uniform_rod("tip", 0.4)
    left_slide, right_slide, tip_slide = (
        sm.JointSpec.prismatic(name, axis=(1, 0, 0), stiffness=float(i))
        for i, name in enumerate(("left_slide", "right_slide", "tip_slide"), start=1)
    )
    spec = sm.ModelSpec(root, root_joint=sm.JointSpec.free())
    spec = spec.attach(left, parent=root.tip, joint=left_slide)
    spec = spec.attach(right, parent=root.tip, joint=right_slide)
    # This metric mount needs a polynomial basis only when visiting the left branch.
    spec = spec.attach(tip, parent=left.frame(s=0.1), joint=tip_slide)
    axial = sm.GVS.legendre(order=0, strain_components=("sigma_x",))
    custom = sm.GVS(
        basis=CosineBasis(strain_components=("sigma_x",)),
        quadrature=sm.GaussLegendre(points=6),
    )
    model = spec.build(
        spatial_discretization={root: axial, left: custom, right: axial, tip: axial}
    )
    run = prepare(model)
    params = run.parameters()
    np.testing.assert_allclose(host(params.link_length), [[0.1, 0.2, 0.4, 0.3]])
    np.testing.assert_equal(host(params.joint_stiffness), [[1, 3, 2]])
    params = params.at[model].set(
        link_length=array([[0.1, 0.2, 0.8, 0.5]]),
        joint_stiffness=array([[4.0, 5.0, 6.0]]),
    )
    np.testing.assert_equal(host(params[tip].length), [0.8])
    np.testing.assert_equal(host(params[right_slide].stiffness), [6])
    q = host(run.state(params).q).copy()
    q[:, 4] = [0.1, 0.2]
    q[:, model[right_slide].layout.q] = 0.03
    q[:, model[right].layout.q] = 0.2
    state = run.state(params, q=array(q))
    pose = host(run.forward_kinematics(params, state, right.tip))
    np.testing.assert_allclose(pose[:, 0, 3], [0.83, 0.93])
    jac = host(run.jacobian(params, state, right.tip))
    assert jac.shape == (2, 6, 13)
    np.testing.assert_equal(jac[:, :, 7:11], 0)
    np.testing.assert_allclose(
        jac[:, 3, :], [[0, 0, 0, 1, 0, 0, 0.1, 0, 0, 0, 0, 1, 0.5]] * 2
    )
    np.testing.assert_equal(host(run.jacobian(params, state, sm.world_frame)), 0)
    for anchor, expected in (
        (right_slide.parent_anchor, 0),
        (right_slide.child_anchor, 1),
    ):
        columns = host(run.jacobian(params, state, anchor))
        np.testing.assert_equal(columns[:, 3, model[right_slide].layout.v], expected)
    with pytest.raises(UnsupportedQueryError, match="fractional"):
        run.forward_kinematics(params, state, tip.tip)


_REFERENCE_CASES = (
    check_compound_screw,
    check_compound_pivots,
    check_screw_derivatives,
    check_redundant_motions,
    check_branch_selection,
    check_arm,
    check_axial_modes,
    check_rod,
    check_rotary_stage,
    check_singular,
    check_serial_frames,
    check_metric_frames,
    check_variable_strain,
    check_rigid_backbone,
    check_spatial_refinement,
    check_constant_strain,
    check_rigid_inertia,
)
MECHANICAL_CASES = [(case, "dense") for case in _REFERENCE_CASES] + [
    (case, "recursive")
    for case in (
        check_compound_screw,
        check_compound_pivots,
        check_redundant_motions,
        check_screw_derivatives,
    )
]
ROD_DYNAMICS_CASES = (serial_model, floating_rod_with_payload, rod_with_rigid_spacer)


def check_hinged_tree(run: ModelRuntime, host: ToHost) -> None:
    """Compare a rigid Y to planar point velocities and Newton's second law.

    Args:
        run: Two double precision worlds of the three hinge mechanism.
        host: Copy a backend result to NumPy.

    Returns:
        None. Check sibling isolation, joint torques and coupled acceleration.
    """
    params = run.parameters()
    model = run.models[0]
    q = np.array([[0.3, 0.65, -0.8], [-0.2, 0.4, -0.7]])
    v = np.array([[0.2, -0.8, 0.3], [-0.7, 0.2, 0.9]])
    # All reference quantities use trunk, left, right order, even if the model
    # declares the right hinge first.
    order = [0, 1, 2] if model.spec.links[1].name == "left" else [0, 2, 1]
    state = run.state(
        params,
        q=run.import_arrays(q[:, order].copy()),
        v=run.import_arrays(v[:, order].copy()),
    )
    inertia = np.zeros((2, 3, 3))
    gravity = np.zeros((2, 3))
    bias = np.zeros((2, 3))
    angles = q @ np.array([[1, 1, 1], [0, 1, 0], [0, 0, 1]])
    unit = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    normal = np.stack((-np.sin(angles), np.cos(angles)), axis=-1)
    for i, (length, mass, moment) in enumerate(
        ((1.0, 2.0, 0.2), (0.8, 1.5, 0.1), (0.6, 1.0, 0.05))
    ):
        angular = np.zeros(3)
        angular[0] = angular[i] = 1
        spin = v @ angular
        lever = normal[:, i, :, None] * angular
        linear = 0.5 * length * lever
        centripetal = -0.5 * length * unit[:, i] * spin[:, None] ** 2
        if i:
            linear[:, :, 0] += normal[:, 0]
            centripetal -= unit[:, 0] * v[:, :1] ** 2
            tip = model.spec.links[order[i]].tip
            pose = host(run.forward_kinematics(params, state, tip))
            jac = host(run.jacobian(params, state, tip))[:, :, order]
            np.testing.assert_allclose(
                pose[:, :2, 3], unit[:, 0] + length * unit[:, i], atol=1e-12
            )
            np.testing.assert_allclose(
                jac[:, 3:5], linear + 0.5 * length * lever, atol=1e-12
            )
            np.testing.assert_array_equal(jac[:, :, 3 - i], 0)
        inertia += mass * (linear.transpose(0, 2, 1) @ linear) + moment * np.outer(
            angular, angular
        )
        gravity += 9.81 * mass * linear[:, 1]
        bias += mass * np.einsum("wij,wi->wj", linear, centripetal)
    terms = run.dynamics_terms(params, state)
    np.testing.assert_allclose(
        host(terms.inertia_matrix)[:, order][:, :, order], inertia, atol=1e-12
    )
    np.testing.assert_allclose(host(terms.gravity_force)[:, order], gravity, atol=1e-12)
    np.testing.assert_allclose(host(terms.coriolis_force)[:, order], bias, atol=1e-12)
    # A torque on the left accelerates the right through the mobile trunk,
    # although the sibling block of the inertia matrix itself is zero.
    torque = np.array([0.0, 1.0, 0.0])
    expected = np.linalg.solve(inertia, torque)
    assert np.all(np.abs(expected[:, 2]) > 1e-3)
    force = run.import_arrays((torque + gravity + bias)[:, order].copy())
    actual = run.forward_dynamics(params, state, external_force=force)
    np.testing.assert_allclose(host(actual)[:, order], expected, atol=1e-10)
    np.testing.assert_allclose(
        host(run.inverse_dynamics(params, state, actual)), host(force), atol=1e-10
    )


def check_mixed_tree(prepare: Prepare, host: ToHost) -> None:
    """Compare the interior fork with the two individual paths through the trunk.

    Args:
        prepare: Bind a model in two double precision worlds.
        host: Copy a backend result to NumPy.

    Returns:
        None. Check path kinematics, virtual work and shared trunk inertia.
    """
    model = mixed_tree(fraction=(0.35, 0.75))
    run = prepare(model)
    params = run.parameters()
    q = np.array([[0.3, -0.5, 0.7, 0.1], [-0.6, 0.9, -0.3, 0.2]])
    velocity = np.array([[0.8, 0.2, -0.2, -0.9], [-0.2, 0.1, 0.4, 0.7]])
    state = run.state(params, q=run.import_arrays(q), v=run.import_arrays(velocity))
    expected = np.zeros((2, 4, 4))
    basis = {item.link: item.spatial_discretization for item in model.link_layouts}
    # Each path includes the complete distributed mass of the trunk. Subtract
    # one copy, including the part beyond the interior attachment.
    for i, edge in enumerate((*model.spec.connections, None)):
        spec = replace(model.spec, connections=() if edge is None else (edge,))
        path = prepare(
            spec.build(
                spatial_discretization={
                    link: basis[link] for link in spec.links if basis[link] is not None
                }
            )
        )
        fields = path.parameters()
        columns = [0, 1] if edge is None else [0, 1, 2 + i]
        x = path.state(fields, q=path.import_arrays(q[:, columns].copy()))
        rows = np.ix_(columns, columns)
        expected[:, rows[0], rows[1]] += (-1 if edge is None else 1) * host(
            path.inertia_matrix(fields, x)
        )
        if edge is None:
            continue
        tip = edge.child.tip
        np.testing.assert_allclose(
            host(run.forward_kinematics(params, state, tip)),
            host(path.forward_kinematics(fields, x, tip)),
            atol=1e-12,
        )
        jac = host(run.jacobian(params, state, tip))
        np.testing.assert_allclose(
            jac[:, :, columns], host(path.jacobian(fields, x, tip)), atol=1e-12
        )
        np.testing.assert_allclose(jac[:, :, 3 - i], 0, atol=1e-13)
        force = np.array([0.4, -0.1, 0.3])
        effort = force @ jac[:, 3:]
        h = 1e-6
        tips = []
        for sign in (1, -1):
            shifted = run.state(params, q=run.import_arrays(q + sign * h * velocity))
            tips.append(host(run.forward_kinematics(params, shifted, tip))[:, :3, 3])
        power = (tips[0] - tips[1]) @ force / (2 * h)
        np.testing.assert_allclose(np.sum(effort * velocity, axis=1), power, atol=1e-9)
    np.testing.assert_allclose(
        host(run.inertia_matrix(params, state)), expected, atol=1e-13
    )


def check_nested_tree(prepare: Prepare, host: ToHost) -> None:
    """Drive one joint of a fork with two children and two siblings.

    Args:
        prepare: Bind the tree in two double precision worlds.
        host: Copy a backend result to NumPy.

    Returns:
        None. Verify the inertial response in depth-first coordinate order.
    """
    bodies = [
        sm.LinkSpec(name, mass=mass, inertia_com=sm.diagonal_inertia(1, 1, 1))
        for name, mass in (
            ("root", 2),
            ("fork", 1),
            ("a", 3),
            ("b", 4),
            ("c", 5),
            ("d", 6),
        )
    ]
    joints = [sm.JointSpec.prismatic(link.name, axis=(1, 0, 0)) for link in bodies]
    spec = sm.ModelSpec(bodies[0], root_joint=joints[0], gravity=(0, 0, 0))
    # Declare both siblings before adding the children of the moving fork.
    for child, parent in enumerate((0, 0, 0, 1, 1), start=1):
        spec = spec.attach(
            bodies[child], parent=bodies[parent].tip, joint=joints[child]
        )
    drive = sm.ActuatorSpec(
        "drive",
        transmission=sm.FixedRatioTransmission(joints[1].coordinate()),
        model=sm.DirectEffort(),
    )
    run = prepare(spec.with_actuators(drive).build())
    params = run.parameters()
    command = np.array([[1.0], [-0.5]])
    control = run.control(drive=run.import_arrays(command))
    dt = 0.001
    integrator = run.integrator(SemiImplicitEuler(), dt=dt)
    result = integrator.rollout(params, run.state(params), control, duration=2 * dt)
    # Equal and opposite forces act on the fork and root. Each undriven
    # slider remains stationary in world axes, so it cancels its parent's motion.
    acceleration = command * np.array([-0.5, 1.5, -1.0, -1.0, 0.5, 0.5])
    np.testing.assert_allclose(
        host(result.continuation.state.v), 2 * dt * acceleration, atol=1e-13
    )
    np.testing.assert_allclose(
        host(result.continuation.state.q), 3 * dt**2 * acceleration, atol=1e-13
    )


def check_branch_failures(prepare: Prepare, host: ToHost) -> None:
    """Isolate a singular leaf and an invalid material in a batch of trees.

    Args:
        prepare: Bind three worlds with recursive dynamics.
        host: Convert a native array to NumPy.

    Returns:
        None. Check failure codes, masking and recovery with edited inputs.
    """
    trunk, left, right, tip = [
        uniform_rod(name, 0.12) for name in ("trunk", "left", "right", "tip")
    ]
    spec = sm.ModelSpec(trunk, gravity=(0, -9.81, 0))
    fork = trunk.frame(fraction=0.65)
    spec = spec.attach(left, parent=fork).attach(right, parent=fork)
    spec = spec.attach(tip, parent=left.tip)
    bend = sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    model = spec.build(
        spatial_discretization={
            trunk: sm.GVS.legendre(order=1, strain_components=("kappa_y", "kappa_z")),
            left: sm.GVS.rigid(),
            tip: bend,
            right: bend,
        }
    )
    run = prepare(model)
    params = (
        run.parameters()
        .at[trunk]
        .set(length=run.import_arrays(np.array([0.12, 0.13, 0.14])))
    )
    state = run.state(params)
    edited = params.at[right].set(
        density=run.import_arrays(np.array([1000.0, 0.0, -1.0]))
    )
    failed, status = run.forward_dynamics(edited, state, errors="return")
    np.testing.assert_array_equal(
        host(status.code), [0, StatusCode.SINGULAR, StatusCode.INVALID_INPUT]
    )
    assert np.isfinite(host(failed)[0]).all()
    assert np.isnan(host(failed)[1:]).all()
    acceleration = run.forward_dynamics(params, state)
    np.testing.assert_allclose(
        host(run.inverse_dynamics(params, state, acceleration)), 0, atol=1e-10
    )


def check_inertia_rank(prepare: Prepare) -> None:
    """Check the rank bound separately from runtime pivot diagnostics.

    Args:
        prepare: Bind a floating rod to a dynamics solver.
    """
    spec = sm.ModelSpec(uniform_rod("beam", 0.2), root_joint=sm.JointSpec.free())
    run = prepare(spec.build(spatial_discretization=sm.GVS.legendre(order=4)))
    params = run.parameters()
    state = run.state(params)
    assert run.inertia_matrix(params, state).shape[-2:] == (36, 36)
    with pytest.raises(ValueError, match="rank at most 30.*quadrature"):
        run.forward_dynamics(params, state)
    # Stiffness can restore rank in the implicit equation.
    run.integrator(LinearlyImplicitEuler(), dt=1e-4).step(params, state)
    sampled = prepare(
        spec.build(
            spatial_discretization=sm.GVS.legendre(
                order=4, quadrature=sm.GaussLegendre(points=6)
            )
        )
    )
    params = sampled.parameters()
    sampled.forward_dynamics(params, sampled.state(params))
