"""Physical model descriptions independent of the numerical backend."""

from .frames import Frame, FrameBinding, Transform, world_frame
from .graph import Closure, Connection, ModelSpec
from .specs import (
    CrossSection,
    InertiaSpec,
    IsotropicMaterial,
    JointSpec,
    LinkSpec,
    diagonal_inertia,
)

__all__ = [
    "Closure",
    "Connection",
    "CrossSection",
    "Frame",
    "FrameBinding",
    "InertiaSpec",
    "IsotropicMaterial",
    "JointSpec",
    "LinkSpec",
    "ModelSpec",
    "Transform",
    "diagonal_inertia",
    "world_frame",
]
