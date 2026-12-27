"""Independent virtual work, filter and superposition checks."""

from dataclasses import replace

import numpy as np

from soromox import model as sm
from tests.cases.mechanisms import compliant_arm, filtered_flexor


def check_actuation(prepare, array, host):
    """Check both reference mechanisms at rest and under imposed rates.

    Args:
        prepare: Bind two double precision worlds.
        array: Make a device array.
        host: Copy a result for reference comparisons.
    """
    arm = compliant_arm()
    drive = sm.ActuatorSpec(
        "shoulder_motor",
        transmission=sm.JointEffort(arm.joints[0], gear=-2.0),
        model=sm.DirectEffort(),
    )
    run = prepare(arm.with_actuators(drive).build())
    p = run.parameters()
    x = run.state(p)
    u = run.control(shoulder_motor=array([[-0.5]]))
    external = array([[0.0, 0.0], [2.0, 0.0]])
    a = run.forward_dynamics(p, x, u, external_force=external)
    expected = np.array([1.0, 3.0]) / (0.04 + 1.0 * 0.25**2 + 0.03 + 0.8 * 0.7**2)
    np.testing.assert_allclose(host(a)[:, 0], expected)
    np.testing.assert_allclose(
        host(run.inverse_dynamics(p, x, a)), [[1.0, 0.0], [3.0, 0.0]], atol=1e-12
    )
    for slope in (0.0, -0.005):
        rod = filtered_flexor()
        link = rod.root
        span = sm.Span(
            link.frame(fraction=0, offset_yz=(0.003, 0)),
            link.frame(fraction=1, offset_yz=(0.003 + 0.2 * slope, 0)),
            routing=sm.routing.PrescribedPath.linear(
                intercept_yz=(0.003, 0), slope_yz=(slope, 0)
            ),
        )
        rod = rod.with_actuators(
            replace(rod.actuators[0], transmission=sm.Tendon(span))
        )
        run = prepare(
            rod.build(
                spatial_discretization=sm.GVS.legendre(
                    order=0, strain_components=("kappa_z",)
                )
            )
        )
        p = run.parameters()
        x = run.state(p, v=array([[2.0]]), actuator_state=array([[0.0], [1.0]]))
        u = run.control(flexor=array([[1.0]]))
        column = 0.2 * (0.003 + 0.1 * slope) / np.hypot(1, slope)
        np.testing.assert_allclose(
            host(run.transmission_coordinates(p, x)), -0.2 * np.hypot(1, slope)
        )
        np.testing.assert_allclose(host(run.actuation_matrix(p, x)), column)
        np.testing.assert_allclose(host(run.transmission_rates(p, x)), 2 * column)
        np.testing.assert_allclose(
            host(run.actuation_force(p, x, u)), [[0.0], [column]]
        )
        rates = run.state_derivative(p, x, u)
        np.testing.assert_allclose(host(rates.q_dot), 2.0)
        np.testing.assert_allclose(host(rates.actuator_state_dot), [[50.0], [0.0]])
        np.testing.assert_allclose(
            host(rates.v_dot), host(run.forward_dynamics(p, x, u))
        )
        np.testing.assert_array_equal(host(x.actuator_state), [[0.0], [1.0]])
