"""NumPy references derived from physical inputs, independent of SoRoMoX."""

import numpy as np

from .mechanisms import Arm, MixedRod


def rectangle(height, width):
    """Area, Iyy and Izz for dimensions along y and z respectively."""
    area = height * width
    return np.array([area, area * width**2 / 12, area * height**2 / 12])


def ellipse(y, z):
    """Area, Iyy and Izz for semi-axes along y and z."""
    area = np.pi * y * z
    return np.array([area, area * z**2 / 4, area * y**2 / 4])


def arm_at_rest(arm: Arm, mass, torque=1.0):
    """Accelerations at q=v=0 and their mass derivatives at fixed COM inertia."""
    mass = np.asarray(mass)
    reach = arm.upper_length + arm.forearm_com
    shoulder = (
        arm.upper_inertia[2]
        + arm.upper_mass * arm.upper_com**2
        + arm.forearm_inertia[2]
        + mass * reach**2
    )
    elbow = arm.forearm_inertia[1] + mass * arm.forearm_com**2
    moment_per_kg = arm.gravity * arm.forearm_com
    acceleration = np.stack((torque / shoulder, mass * moment_per_kg / elbow), axis=-1)
    derivative = np.stack(
        (
            -torque * reach**2 / shoulder**2,
            moment_per_kg * arm.forearm_inertia[1] / elbow**2,
        ),
        axis=-1,
    )
    return acceleration, derivative


def filtered_motion(command, time, tau):
    """Exact q, v, z from rest for q'=v, v'=z, tau z'=command-z."""
    rise = -np.expm1(-time / tau)
    return np.asarray(command)[..., None] * np.stack(
        (time**2 / 2 - time * tau + tau**2 * rise, time - tau * rise, rise),
        axis=-1,
    )


def planar_tip(rod: MixedRod, q):
    """Integrate the unit tangent directly. Return x, y and unwrapped heading."""
    k1, k2, angle, mean, slope = q
    length = rod.proximal.length / 2
    tip = 0j
    heading = 0.0
    for curvature in (k1, k2):
        turn = length * curvature
        # The chord points along the tangent at the middle of the arc.
        tip += length * np.sinc(turn / (2 * np.pi)) * np.exp(1j * (heading + turn / 2))
        heading += turn
    tip += rod.parent_x * np.exp(1j * heading)
    heading += rod.parent_yaw + angle
    tip -= rod.child_x * np.exp(1j * heading)

    # Integral of curvature mean + slope * (2u - 1) on u in [0, 1].
    nodes, weights = np.polynomial.legendre.leggauss(32)
    u = (nodes + 1) / 2
    theta = heading + rod.distal_length * (mean * u + slope * (u**2 - u))
    tip += rod.distal_length * (weights @ np.exp(1j * theta)) / 2
    return np.array([tip.real, tip.imag, heading + rod.distal_length * mean])


def pinned_rod_inertia(length: float | np.ndarray) -> float | np.ndarray:
    """Compute the transverse inertia of the uniform cylinder about its end.

    Args:
        length: Cylinder lengths in meters, with radius 0.01 m and density 1000 kg/m³.

    Returns:
        Inertia about the pin in kg m².
    """
    return 1000 * np.pi * 0.01**2 * length * (length**2 / 3 + 0.01**2 / 4)
