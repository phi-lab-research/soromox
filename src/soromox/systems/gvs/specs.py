"""GVS segment construction specification."""

from dataclasses import dataclass

from soromox.systems.components import JointSpec, LinkSpec
from soromox.systems.gvs.strain_parameterization import StrainParameterization

__all__ = ["GVSSegment"]


@dataclass(kw_only=True)
class GVSSegment:
    """Describe one joint and continuum link for GVS construction.

    Attributes:
        joint: Joint preceding the continuum link.
        link: Physical geometry, reference strain, and material or generalized matrices.
        strain_parameterization: Executable strain increment as a function of
            normalized backbone coordinate and local configuration.
        num_gauss_points: Number of interior Gauss quadrature nodes per link.
    """

    joint: JointSpec
    link: LinkSpec
    strain_parameterization: StrainParameterization
    num_gauss_points: int = 5

    def __post_init__(self) -> None:
        """Validate the strain parameterization type.

        Returns:
            None. Raises TypeError for an invalid parameterization.
        """
        if not isinstance(self.strain_parameterization, StrainParameterization):
            raise TypeError("strain_parameterization must be a StrainParameterization.")
