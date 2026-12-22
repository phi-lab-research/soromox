"""SI inputs shared by the examples in #325 and future model builders."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Flexor:
    """Straight rectangular rod with a tendon at a fixed material offset."""

    length: float = 0.20
    height: float = 0.012
    width: float = 0.008
    density: float = 1050.0
    young_modulus: float = 2e6
    poisson_ratio: float = 0.45
    offset_y: float = 0.003
    time_constant: float = 0.02


@dataclass(frozen=True)
class MixedRod:
    """Two constant curvature cells, a hinge and a linear curvature field."""

    proximal: Flexor = Flexor()
    distal_length: float = 0.15
    distal_radius: float = 0.008
    distal_density: float = 1000.0
    distal_young_modulus: float = 1.5e6
    parent_x: float = 0.01
    parent_yaw: float = 0.3
    child_x: float = -0.005


@dataclass(frozen=True)
class Arm:
    """Straight links along +x, shoulder about +z and elbow about +y."""

    upper_length: float = 0.5
    upper_mass: float = 1.0
    upper_com: float = 0.25
    upper_inertia: tuple[float, ...] = (0.02, 0.03, 0.04)
    forearm_length: float = 0.4
    forearm_mass: float = 0.8
    forearm_com: float = 0.20
    forearm_inertia: tuple[float, ...] = (0.01, 0.02, 0.03)
    stiffness: tuple[float, float] = (0.5, 0.3)
    damping: tuple[float, float] = (0.02, 0.01)
    gravity: float = 9.81
