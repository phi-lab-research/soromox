"""Verify the reference calculations using only physical inputs."""

import numpy as np
import pytest

from .inputs import FOREARM_MASSES, MIXED_Q, directions
from .mechanisms import Arm, Flexor, MixedRod
from .references import arm_at_rest, ellipse, filtered_motion, planar_tip, rectangle


def check(actual, expected, *, atol=1e-12, rtol=1e-11):
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False)


def test_rectangle_and_concentrated_gravity_load():
    rod = Flexor()
    # Two point Gauss integration on each axis integrates the moments exactly.
    y, z = np.meshgrid(
        *[np.array([-a, a]) / np.sqrt(12) for a in (rod.height, rod.width)]
    )
    area, iy, iz = rectangle(rod.height, rod.width)
    weight = rod.height * rod.width / 4
    check(
        [area, iy, iz],
        weight * np.array([y.size, (z**2).sum(), (y**2).sum()]),
        atol=1e-22,
    )

    # Distributed rod mass at its centroid and a separate 50 g sensor at 75 mm.
    rod_mass = area * rod.length * rod.density
    sensor_force = np.array([0, 0, -0.05 * 9.81])
    moment = np.cross([0.075, 0, 0], sensor_force)
    check(rod_mass, 0.02016)
    check(moment, [0, 0.0367875, 0])

    # Differentiate gravitational potential for a rotation about +y.
    def potential(theta):
        return -9.81 * np.sin(theta) * (rod_mass * rod.length / 2 + 0.05 * 0.075)

    h = 1e-6
    check(
        -(potential(h) - potential(-h)) / (2 * h),
        moment[1] + rod_mass * 9.81 * rod.length / 2,
    )


@pytest.mark.parametrize("y,z", [(0.01, 0.01), (0.012, 0.008)])
def test_hollow_section_moments(y, z):
    # Map an annulus to the section. Use polar quadrature independent of
    # the outer-minus-inner formula, including the area Jacobian.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    r = 0.75 + nodes[:, None] / 4
    angle = 2 * np.pi * np.arange(16) / 16
    d_area = y * z * r * weights[:, None] / 4 * (2 * np.pi / 16)
    points_y, points_z = y * r * np.cos(angle), z * r * np.sin(angle)
    integrals = [
        (d_area * f).sum() for f in (np.ones_like(points_y), points_z**2, points_y**2)
    ]
    check(ellipse(y, z) - ellipse(y / 2, z / 2), integrals, atol=1e-22)


def test_arm_torque_balance_and_parameter_derivatives():
    arm = Arm()
    masses = np.array(FOREARM_MASSES)
    acceleration, derivative = arm_at_rest(arm, masses)
    # Assemble the mass matrix from point velocities and rotation axes.
    axes = np.array([[0, 0, 1], [0, 1, 0]])
    origin = np.array([[0, 0, 0], [arm.upper_length, 0, 0]])
    for mass, actual in zip(masses, acceleration, strict=True):
        inertia = np.zeros((2, 2))
        load = np.array([1.0, 0.0])
        for m, x, tensor, count in (
            (arm.upper_mass, arm.upper_com, arm.upper_inertia, 1),
            (mass, arm.upper_length + arm.forearm_com, arm.forearm_inertia, 2),
        ):
            angular = axes[:count]
            linear = np.cross(angular, [x, 0, 0] - origin[:count])
            inertia[:count, :count] += (
                m * linear @ linear.T + angular @ np.diag(tensor) @ angular.T
            )
            load[:count] += linear @ [0, 0, -arm.gravity * m]
        check(inertia @ actual, load)
        assert np.linalg.eigvalsh(inertia).min() > 0
    direction = directions(len(masses), 1)
    for h in (1e-4, 1e-5):
        plus, _ = arm_at_rest(arm, masses + h * direction[:, 0])
        minus, _ = arm_at_rest(arm, masses - h * direction[:, 0])
        check((plus - minus) / (2 * h), derivative * direction, rtol=1e-7)


def test_filter_response_and_coupled_motion():
    tau = Flexor().time_constant
    commands = np.array([1.0, 2.0])
    check(filtered_motion(commands, 0.0, tau), np.zeros((2, 3)))
    # Convolution with the impulse responses of zero, one and two integrators.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    for t in (0.015, tau, 2 * tau):
        age = t * (nodes + 1) / 2
        impulse = np.exp(-(t - age) / tau) / tau
        kernels = np.stack((age**2 / 2, age, np.ones_like(age)))
        response = kernels @ (impulse * weights) * t / 2
        check(filtered_motion(commands, t, tau), commands[:, None] * response)


@pytest.mark.parametrize("mounted", [False, True])
def test_planar_rod_against_discrete_tangent_integration(mounted):
    rod = MixedRod() if mounted else MixedRod(parent_x=0, parent_yaw=0, child_x=0)
    k1, k2, hinge, mean, slope = MIXED_Q
    # Integrate curvature numerically, using one oriented chord per interval.
    n = 4096
    ds = rod.proximal.length / n
    turns = np.repeat([k1, k2], n // 2) * ds
    angles = np.cumsum(turns)
    base = angles[-1]
    point = ds * np.exp(1j * (angles - turns / 2)).sum()
    point += rod.parent_x * np.exp(1j * base)
    base += rod.parent_yaw + hinge
    point -= rod.child_x * np.exp(1j * base)
    ds = rod.distal_length / n
    turns = (mean + slope * ((2 * np.arange(n) + 1) / n - 1)) * ds
    angles = base + np.cumsum(turns)
    point += ds * np.exp(1j * (angles - turns / 2)).sum()
    check(planar_tip(rod, MIXED_Q), [point.real, point.imag, angles[-1]], atol=2e-10)
    check(planar_tip(rod, np.zeros(5))[2], rod.parent_yaw)
