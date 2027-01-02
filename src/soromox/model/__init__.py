"""Physical mechanisms and spatial layouts independent of the numerical backend."""

from .actuation.actuator_models import (
    CustomActuatorModel,
    DirectEffort,
)
from .actuation.actuators import ActuatorSpec
from .actuation.filters import FirstOrderFilter
from .actuation.passive import CoordinateImpedance, ElasticTendon
from .actuation.transmissions import (
    Chamber,
    FixedRatioTransmission,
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
from .constitutive_laws import RodConstitutiveLaw
from .constraints import (
    Closure,
    CoordinateConstraint,
    TransmissionCoordinateConstraint,
)
from .cross_sections import (
    CrossSection,
    CrossSectionProfile,
)
from .frames import Frame, FrameBinding, Transform, world_frame
from .graph import Connection, ModelSpec
from .layout import JointLayout, LinkLayout
from .materials import IsotropicMaterial, MaterialProfile, SectionalLinearMaterial
from .model import Model
from .parameter_refs import ModelParameters, ParameterRef, ParameterSelection
from .parameters import FieldSpec
from .quadrature import GaussLegendre, QuadratureLayout
from .selection import ActuatorSelection, Chain, CoordinateSelection
from .spatial_discretization import GVS
from .specs import Coordinate, InertiaSpec, JointSpec, LinkSpec, diagonal_inertia
from .strain_basis import LegendreBasis, PolynomialBasis, StrainBasis
from .views import Actuator, CoordinateView, Inertia, Joint, Link

__all__ = [
    "Actuator",
    "ActuatorSelection",
    "ActuatorSpec",
    "Attenuation",
    "Branch",
    "BranchedRoute",
    "Capstan",
    "Chain",
    "Chamber",
    "Closure",
    "Connection",
    "Coordinate",
    "CoordinateConstraint",
    "TransmissionCoordinateConstraint",
    "CoordinateImpedance",
    "CoordinateSelection",
    "FixedRatioTransmission",
    "CoordinateView",
    "CrossSection",
    "CrossSectionProfile",
    "CustomActuatorModel",
    "Cylinder",
    "CylinderWrap",
    "DirectEffort",
    "ElasticTendon",
    "FieldSpec",
    "FirstOrderFilter",
    "Frame",
    "FrameBinding",
    "GVS",
    "GaussLegendre",
    "Guide",
    "Inertia",
    "InertiaSpec",
    "IsotropicMaterial",
    "RodConstitutiveLaw",
    "SectionalLinearMaterial",
    "MaterialProfile",
    "Joint",
    "JointLayout",
    "JointSpec",
    "StrainBasis",
    "LegendreBasis",
    "Link",
    "LinkLayout",
    "LinkSpec",
    "Model",
    "ModelParameters",
    "ModelSpec",
    "ParameterRef",
    "ParameterSelection",
    "PolynomialBasis",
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
