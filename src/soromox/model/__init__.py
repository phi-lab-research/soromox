"""Physical mechanisms and spatial layouts independent of the numerical backend."""

from .actuation import routing
from .actuation.laws import (
    ActuatorSpec,
    CustomLaw,
    DirectEffort,
    FilteredPressure,
    FilteredTension,
)
from .actuation.passive import ElasticCable, JointImpedance
from .actuation.providers import ProviderField, ProviderSpec
from .actuation.route import (
    Attenuation,
    Branch,
    BranchedRoute,
    Capstan,
    Cylinder,
    CylinderWrap,
    Guide,
    Route,
    Span,
    Spool,
)
from .actuation.transmissions import Chamber, FixedTransmission, JointEffort, Tendon
from .cross_sections import CrossSection, CrossSectionProfile, IsotropicMaterial
from .frames import Frame, FrameBinding, Transform, world_frame
from .graph import Closure, Connection, ModelSpec
from .layout import JointLayout, LinkLayout
from .model import Model
from .quadrature import GaussLegendre, QuadratureLayout
from .spatial_discretization import GVS, LegendreBasis
from .specs import InertiaSpec, JointSpec, LinkSpec, diagonal_inertia

__all__ = [
    "ActuatorSpec",
    "Attenuation",
    "Branch",
    "BranchedRoute",
    "Capstan",
    "Chamber",
    "Closure",
    "Connection",
    "CrossSection",
    "CrossSectionProfile",
    "CustomLaw",
    "Cylinder",
    "CylinderWrap",
    "DirectEffort",
    "ElasticCable",
    "FilteredPressure",
    "FilteredTension",
    "FixedTransmission",
    "Frame",
    "FrameBinding",
    "GVS",
    "GaussLegendre",
    "Guide",
    "InertiaSpec",
    "IsotropicMaterial",
    "JointEffort",
    "JointImpedance",
    "JointLayout",
    "JointSpec",
    "LegendreBasis",
    "LinkLayout",
    "LinkSpec",
    "Model",
    "ModelSpec",
    "ProviderField",
    "ProviderSpec",
    "QuadratureLayout",
    "Route",
    "Span",
    "Spool",
    "Tendon",
    "Transform",
    "diagonal_inertia",
    "routing",
    "world_frame",
]
