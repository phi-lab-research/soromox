"""Physical mechanisms and spatial layouts independent of the numerical backend."""

from .actuation.actuator_models import (
    CustomActuatorModel,
    DirectEffort,
    FilteredPressure,
    FilteredTension,
)
from .actuation.actuators import ActuatorSpec
from .actuation.passive import ElasticTendon, JointImpedance
from .actuation.transmissions import (
    Chamber,
    FixedTransmission,
    JointEffort,
    Pushrod,
    Tendon,
    ThreadlikeTransmission,
    routing,
)
from .actuation.transmissions.friction import Attenuation, Capstan
from .actuation.transmissions.routing.route import (
    Branch,
    BranchedRoute,
    Cylinder,
    CylinderWrap,
    Guide,
    Route,
    Span,
    Spool,
)
from .cross_sections import CrossSection, CrossSectionProfile, IsotropicMaterial
from .frames import Frame, FrameBinding, Transform, world_frame
from .graph import Closure, Connection, ModelSpec
from .layout import JointLayout, LinkLayout
from .model import Model
from .parameters import FieldSpec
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
    "CustomActuatorModel",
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
    "Pushrod",
    "QuadratureLayout",
    "Route",
    "Span",
    "Spool",
    "Tendon",
    "ThreadlikeTransmission",
    "Transform",
    "diagonal_inertia",
    "routing",
    "world_frame",
]
