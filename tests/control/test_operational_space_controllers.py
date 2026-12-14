import jax.numpy as jnp
import pytest

from soromox.actuation import AffineGeneralizedCoordinateActuator
from soromox.control.operational_space import (
    ImpedanceControlTracker,
    SynergisticController,
)
from soromox.control.pid_control import PIDControl
from soromox.coordinate_transformations import OperationalSpaceDynamics
from soromox.systems import PCS, LinkSpec, PlanarPCS
from soromox.systems.system_state import SystemState


class FakeOperationalSpaceDynamics:
    n_operational_space = 2

    def __init__(self, robot):
        self.robot = robot
        self.B_task = jnp.eye(2)

    def jacobian_and_time_derivative(self, q, v):
        return jnp.eye(2), jnp.zeros((2, 2))

    def dynamically_consistent_pseudoinverse(self, q):
        return jnp.eye(2)

    def inertia_matrix(self, q):
        return self.robot.inertia_matrix(q)

    def operational_space_poses(self, q):
        return q

    def compute_task_pose_error(self, x_full, x_des_full):
        return x_des_full - x_full

    def mu_x(self, q, v):
        return jnp.array([[0.0, 1.0], [-1.0, 0.0]])


@pytest.mark.parametrize("feedback_linearization", ["full", "partial"])
def test_impedance_control_tracker_computes_operational_space_control(
    fake_dynamics_robot_factory,
    make_reference_factory,
    feedback_linearization,
):
    robot = fake_dynamics_robot_factory(jnp.array([[2.0, 0.0], [0.0, 4.0]]))
    osd = FakeOperationalSpaceDynamics(robot)
    reference = make_reference_factory(
        x_des=[1.0, -0.5],
        xd_des=[0.2, 0.3],
        xdd_des=[0.4, -0.2],
    )

    with pytest.warns(UserWarning, match="configuration-independent"):
        controller = ImpedanceControlTracker(
            osd,
            reference,
            K_x=jnp.array([2.0, 3.0]),
            D_x=jnp.array([[0.5, 0.0], [0.0, 0.25]]),
            feedback_linearization=feedback_linearization,
        )

    state = SystemState(t=jnp.array(0.0), y=jnp.array([0.2, -0.1, 0.5, -0.25]))
    u_control, control_state_dot = controller(state)

    q, v = jnp.split(state.y, 2)
    J, _ = osd.jacobian_and_time_derivative(q, v)
    J_bar = osd.dynamically_consistent_pseudoinverse(q)
    tau_task_forces = robot.elastic_force(q) + robot.damping_matrix(q) @ v
    tau_cancel_task = J.T @ (J_bar.T @ tau_task_forces)
    if feedback_linearization == "full":
        v_coriolis = v
    else:
        null_space_projector = jnp.eye(robot.num_internal_dofs) - J_bar @ J
        v_coriolis = null_space_projector @ v
    tau_cancel_coriolis = J.T @ (osd.mu_x(q, v) @ v_coriolis)
    xdd_des = osd.B_task.T @ reference.xdd_des_fn(state.t)
    tau_feedforward = J.T @ (osd.inertia_matrix(q) @ xdd_des)
    e_x = osd.compute_task_pose_error(q, reference.x_des_fn(state.t))
    ed_x = reference.xd_des_fn(state.t) - J @ v
    tau_pd = J.T @ (
        controller._apply_gain(controller.K_x, e_x)
        + controller._apply_gain(controller.D_x, ed_x)
    )
    tau_expected = (
        tau_cancel_task
        + robot.gravitational_force(q)
        + tau_cancel_coriolis
        + tau_feedforward
        + tau_pd
    )
    expected = jnp.linalg.inv(robot.actuation_matrix(q)) @ tau_expected

    assert jnp.allclose(u_control, expected)
    assert control_state_dot is None


def test_impedance_control_tracker_rejects_unknown_feedback_linearization(
    fake_dynamics_robot_factory, make_reference_factory
):
    with pytest.raises(ValueError, match="either 'full' or 'partial'"):
        ImpedanceControlTracker(
            FakeOperationalSpaceDynamics(
                fake_dynamics_robot_factory(jnp.eye(2)),
            ),
            make_reference_factory([0.0, 0.0], [0.0, 0.0]),
            K_x=1.0,
            D_x=1.0,
            feedback_linearization="invalid",
        )


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (jnp.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]), "square actuation"),
        (jnp.array([[1.0, 0.0], [0.0, 0.0]]), "invertible"),
    ],
)
def test_impedance_control_tracker_rejects_unsupported_actuation(
    fake_dynamics_robot_factory, make_reference_factory, matrix, message
):
    with pytest.raises(ValueError, match=message):
        ImpedanceControlTracker(
            FakeOperationalSpaceDynamics(fake_dynamics_robot_factory(matrix)),
            make_reference_factory([0.0, 0.0], [0.0, 0.0]),
            K_x=1.0,
            D_x=1.0,
        )


@pytest.mark.parametrize(
    ("model", "reference_strain", "base_pose"),
    [
        (PlanarPCS, [0, 1, 0], [0.3, 0.2, -0.1]),
        (PCS, [0, 0, 0, 1, 0, 0], [0, 0, 0.6, 0.8, 0.2, -0.1, 0.05]),
    ],
)
def test_synergistic_controller_matches_current_base_pose(
    model, reference_strain, base_pose, make_reference_factory
):
    link = LinkSpec.circular(
        length=0.1,
        radius=0.01,
        density=1000.0,
        young_modulus=1e5,
        shear_modulus=4e4,
        material_damping_coefficient=100.0,
        reference_strain=reference_strain,
    )
    # Drive one shear strain and control the corresponding tip position.
    n = len(reference_strain)
    actuator = AffineGeneralizedCoordinateActuator.from_routing(jnp.eye(n)[-1:])
    pose = jnp.array(base_pose)
    floating = model.from_links([link], actuators=actuator, floating_base=True)
    fixed = model.from_links([link], actuators=actuator, base_pose=pose)
    reference = make_reference_factory(jnp.zeros(n), jnp.zeros(n))
    gains = PIDControl(Kp=2.0, Ki=0.0, Kd=0.5)

    def command(robot, q, v):
        dynamics = OperationalSpaceDynamics(
            robot, s_ps=jnp.array([0.1]), task_selector=jnp.arange(n) == n - 1
        )
        controller = SynergisticController(dynamics, reference, gains)
        u, _ = controller(SystemState(t=jnp.array(0.2), y=robot.pack_state(q, v)))
        return u

    q = jnp.linspace(-0.02, 0.03, n)
    v = jnp.linspace(0.04, -0.01, n)
    expected = command(fixed, q, v)
    actual = command(
        floating,
        floating.pack_configuration(q, base_pose=pose),
        floating.pack_velocity(v, base_velocity=jnp.linspace(-0.1, 0.2, n)),
    )
    assert actual.shape == (1,)
    assert jnp.all(jnp.isfinite(actual))
    assert not jnp.allclose(expected, 0.0)
    assert jnp.allclose(actual, expected, rtol=1e-10, atol=1e-12)
