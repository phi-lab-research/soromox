"""Physical mechanisms and spatial layouts independent of the numerical backend."""

from .actuation import routing
from .actuation.actuators import (
    ActuatorSpec,
    CustomLaw,
    DirectEffort,
    FilteredPressure,
    FilteredTension,
)
from .actuation.custom_implementations import FieldSpec, ImplementationSpec
from .actuation.passive import ElasticTendon, JointImpedance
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
from .actuation.transmissions import (
    Chamber,
    FixedTransmission,
    JointEffort,
    ThreadlikeTransmission,
)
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
    "ElasticTendon",
    "FieldSpec",
    "FilteredPressure",
    "FilteredTension",
    "FixedTransmission",
    "Frame",
    "FrameBinding",
    "GVS",
    "GaussLegendre",
    "Guide",
    "ImplementationSpec",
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
    "QuadratureLayout",
    "Route",
    "Span",
    "Spool",
    "ThreadlikeTransmission",
    "Transform",
    "diagonal_inertia",
    "routing",
    "world_frame",
]
