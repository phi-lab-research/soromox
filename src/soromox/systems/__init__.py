"""Public systems API."""

from typing import TYPE_CHECKING

from soromox._lazy import lazy_exports

# ruff: noqa: F401
if TYPE_CHECKING:
    from soromox.autodiff import (
        custom_jvp_enabled,
        custom_jvp_mode,
        set_custom_jvp_enabled,
    )
    from soromox.systems.articulated.params import (
        ArticulatedSoftRobotParams,
        McKibbenActuatedUMArmParams,
    )
    from soromox.systems.components import (
        ContinuumLinkParams,
        CrossSectionGeometry,
        CrossSectionParams,
        IsotropicMaterial,
        IsotropicMaterialParams,
        JointParams,
        JointSpec,
        LinearProfile,
        LinkSpec,
        SectionalLinearMaterial,
        StrandCrossSection,
        shear_modulus_from_poisson_ratio,
    )
    from soromox.systems.components.inertia import spatial_inertia
    from soromox.systems.components.rod_constitutive_laws import (
        RodConstitutiveLaw,
        RodCrossSectionProperties,
        TorsionRodModel,
        TransverseShearRodModel,
    )
    from soromox.systems.dynamical_system import DynamicalSystem
    from soromox.systems.gvs.params import (
        GVSJointParams,
        GVSLinkParams,
        GVSParams,
        GVSSegmentParams,
    )
    from soromox.systems.gvs.strain_parameterization import (
        FixedBasisStrainParameterization,
        GaussianPulseStrainParameterization,
        SigmoidStrainParameterization,
        StrainParameterization,
        SumStrainParameterization,
    )
    from soromox.systems.gvs.structures import (
        GVSJointStructure,
        GVSLinkStructure,
        GVSSegmentStructure,
        GVSStrainBasisStructure,
        GVSStructure,
    )
    from soromox.systems.params import (
        DEFAULT_GRAVITY_MAGNITUDE,
        BaseArticulatedSoftRobotParams,
        BaseContinuumSoftRobotParams,
        BaseSoftRobotParams,
        BaseSystemParams,
    )
    from soromox.systems.pcs.params import (
        ISupportParams,
        PCSParams,
        PlanarHSAParams,
        PlanarPCSParams,
    )
    from soromox.systems.pcs.structures import (
        ISupportStructure,
        PCSStructure,
        PlanarHSAStructure,
        PlanarPCSStructure,
    )
    from soromox.systems.pendulum.params import PendulumParams
    from soromox.systems.soft_robot import SoftRobot
    from soromox.systems.system_state import EnvironmentState, SystemState

    from .articulated import ArticulatedSoftRobot, McKibbenActuatedUMArm
    from .gvs import (
        GVS,
        GVSSegment,
        Helicoidal,
        HelicoidalBackboneParams,
        HelicoidalHelixParams,
    )
    from .pcs import (
        PCS,
        ISupport,
        PlanarHSA,
        PlanarPCS,
    )
    from .pendulum import Pendulum

__all__, __getattr__, __dir__ = lazy_exports(
    __name__,
    {
        "soromox.autodiff": [
            "custom_jvp_enabled",
            "custom_jvp_mode",
            "set_custom_jvp_enabled",
        ],
        ".articulated.params": [
            "ArticulatedSoftRobotParams",
            "McKibbenActuatedUMArmParams",
        ],
        ".components": [
            "ContinuumLinkParams",
            "CrossSectionGeometry",
            "CrossSectionParams",
            "IsotropicMaterial",
            "IsotropicMaterialParams",
            "JointParams",
            "JointSpec",
            "LinearProfile",
            "LinkSpec",
            "SectionalLinearMaterial",
            "StrandCrossSection",
            "shear_modulus_from_poisson_ratio",
        ],
        ".components.inertia": ["spatial_inertia"],
        ".components.rod_constitutive_laws": [
            "RodConstitutiveLaw",
            "RodCrossSectionProperties",
            "TorsionRodModel",
            "TransverseShearRodModel",
        ],
        ".dynamical_system": ["DynamicalSystem"],
        ".gvs.params": [
            "GVSJointParams",
            "GVSLinkParams",
            "GVSParams",
            "GVSSegmentParams",
        ],
        ".gvs.strain_parameterization": [
            "FixedBasisStrainParameterization",
            "GaussianPulseStrainParameterization",
            "SigmoidStrainParameterization",
            "StrainParameterization",
            "SumStrainParameterization",
        ],
        ".gvs.structures": [
            "GVSJointStructure",
            "GVSLinkStructure",
            "GVSSegmentStructure",
            "GVSStrainBasisStructure",
            "GVSStructure",
        ],
        ".params": [
            "DEFAULT_GRAVITY_MAGNITUDE",
            "BaseArticulatedSoftRobotParams",
            "BaseContinuumSoftRobotParams",
            "BaseSoftRobotParams",
            "BaseSystemParams",
        ],
        ".pcs.params": [
            "ISupportParams",
            "PCSParams",
            "PlanarHSAParams",
            "PlanarPCSParams",
        ],
        ".pcs.structures": [
            "ISupportStructure",
            "PCSStructure",
            "PlanarHSAStructure",
            "PlanarPCSStructure",
        ],
        ".pendulum.params": ["PendulumParams"],
        ".soft_robot": ["SoftRobot"],
        ".system_state": ["EnvironmentState", "SystemState"],
        ".articulated": ["ArticulatedSoftRobot", "McKibbenActuatedUMArm"],
        ".gvs": [
            "GVS",
            "GVSSegment",
            "Helicoidal",
            "HelicoidalBackboneParams",
            "HelicoidalHelixParams",
        ],
        ".pcs": ["PCS", "ISupport", "PlanarHSA", "PlanarPCS"],
        ".pendulum": ["Pendulum"],
    },
)
