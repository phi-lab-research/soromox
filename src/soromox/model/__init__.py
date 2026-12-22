"""Physical mechanisms and spatial layouts independent of the numerical backend."""

from .cross_sections import CrossSection, CrossSectionProfile, IsotropicMaterial
from .frames import Frame, FrameBinding, Transform, world_frame
from .graph import Closure, Connection, ModelSpec
from .layout import JointLayout, LinkLayout
from .model import Model
from .quadrature import GaussLegendre, QuadratureLayout
from .spatial_discretization import GVS, LegendreBasis
from .specs import InertiaSpec, JointSpec, LinkSpec, diagonal_inertia

__all__ = [
    "GVS",
    "Closure",
    "Connection",
    "CrossSection",
    "CrossSectionProfile",
    "Frame",
    "FrameBinding",
    "GaussLegendre",
    "InertiaSpec",
    "IsotropicMaterial",
    "JointLayout",
    "JointSpec",
    "LegendreBasis",
    "LinkLayout",
    "LinkSpec",
    "Model",
    "ModelSpec",
    "QuadratureLayout",
    "Transform",
    "diagonal_inertia",
    "world_frame",
]
