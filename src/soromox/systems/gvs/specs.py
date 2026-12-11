"""GVS-specific segment and strain-basis construction specifications."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from jax import Array

from soromox.systems.components import JointSpec, LinkSpec
from soromox.systems.gvs.strain_parameterization import (
    FixedBasisStrainParameterization,
    StrainParameterization,
)
from soromox.systems.gvs.strain_parameterization.fixed_basis import COMPONENTS

__all__ = ["GVSSegment", "StrainBasisSpec"]

StrainComponent = Literal[
    "kappa_x",
    "kappa_y",
    "kappa_z",
    "sigma_x",
    "sigma_y",
    "sigma_z",
]
BasisType = Literal[
    "monomial",
    "legendre",
    "chebyshev",
    "fourier",
    "gaussian",
    "imq",
]

_COMPONENT_INDEX = {
    "kappa_x": 0,
    "kappa_y": 1,
    "kappa_z": 2,
    "sigma_x": 3,
    "sigma_y": 4,
    "sigma_z": 5,
}


def _component_mask(
    selector: Array | list | tuple[StrainComponent, ...],
) -> Array | list:
    if isinstance(selector, (list, tuple)) and all(
        isinstance(item, str) for item in selector
    ):
        mask = [0, 0, 0, 0, 0, 0]
        for component in selector:
            try:
                mask[_COMPONENT_INDEX[component]] = 1
            except KeyError as exc:
                raise ValueError(f"Unknown strain component {component!r}.") from exc
        return mask
    return selector


def _orders_vector(order: int | Array | list | tuple) -> Array | list:
    return [order] * 6 if isinstance(order, int) else order


@dataclass
class StrainBasisSpec:
    """Describe the variable-strain basis used by one GVS link.

    String-valued strain selectors are converted to the six-component mask used
    internally by GVS. A scalar basis order is replicated for all six strain
    components, including inactive components.

    Attributes:
        type: Basis family. Supported values are ``"monomial"``, ``"legendre"``,
            ``"chebyshev"``, ``"fourier"``, ``"gaussian"``, and ``"imq"``.
        strain_selector: Active strain components, supplied either as a
            six-element numeric mask or as a sequence of component names. The
            supported names are ``kappa_x``, ``kappa_y``, ``kappa_z``,
            ``sigma_x``, ``sigma_y``, and ``sigma_z``.
        basis_order: Basis order supplied as one integer for every strain
            component or as a six-element array-like value.
    """

    type: BasisType
    strain_selector: Array | list | tuple[StrainComponent, ...]
    basis_order: int | Array | list | tuple

    def __post_init__(self) -> None:
        self.type = self.type.lower()  # type: ignore[assignment]
        self.strain_selector = _component_mask(self.strain_selector)
        self.basis_order = _orders_vector(self.basis_order)


@dataclass(init=False)
class GVSSegment:
    """Construction inputs, ordered joint, link, parameterization, quadrature.

    ``strain_parameterization`` is an executable strain increment function.
    The legacy ``basis`` keyword remains a construction adapter; new code should
    use ``strain_parameterization``. General fields currently support JAX
    sampling, kinematics, and mechanics.
    """

    joint: JointSpec
    link: LinkSpec
    strain_parameterization: StrainParameterization
    num_gauss_points: int

    def __init__(
        self,
        *,
        joint: JointSpec,
        link: LinkSpec,
        strain_parameterization: StrainParameterization | None = None,
        num_gauss_points: int = 5,
        basis: StrainBasisSpec | None = None,
    ) -> None:
        """Construct the component from its physical and structural inputs.

        Args:
            joint: Joint specification preceding the continuum link.
            link: Physical link parameters including reference strain, section, and
                material.
            strain_parameterization: Executable link strain-increment specification.
            num_gauss_points: Number of interior Gauss quadrature nodes per link.
            basis: Fixed-basis specification or native basis descriptors used by the
                operation.

        Returns:
            None. Initializes the instance and validates its static layout.
        """
        if (strain_parameterization is None) == (basis is None):
            raise ValueError("Provide exactly one of strain_parameterization or basis.")
        if basis is not None:
            mask = tuple(basis.strain_selector)
            orders = tuple(basis.basis_order)
            if (
                len(mask) != 6
                or len(orders) != 6
                or any(int(v) not in (0, 1) or v != int(v) for v in mask)
            ):
                raise ValueError(
                    "Legacy basis requires a six-component binary mask and orders."
                )
            strain_parameterization = FixedBasisStrainParameterization(
                family=basis.type,
                components=tuple(
                    c for c, active in zip(COMPONENTS, mask, strict=True) if active
                ),
                order=tuple(
                    int(o) for o, active in zip(orders, mask, strict=True) if active
                ),
            )
        if not isinstance(strain_parameterization, StrainParameterization):
            raise TypeError("strain_parameterization must be a StrainParameterization.")
        self.joint = joint
        self.link = link
        self.strain_parameterization = strain_parameterization
        self.num_gauss_points = num_gauss_points

    @property
    def basis(self) -> StrainBasisSpec:
        """Legacy execution description, derived from the parameterization.

        Returns:
            Legacy fixed-basis specification, or None for configuration-dependent
            parameterizations.
        """
        field = self.strain_parameterization
        if type(field) is not FixedBasisStrainParameterization:
            raise NotImplementedError(
                "A fixed basis description is available only for FixedBasisStrainParameterization."
            )
        return StrainBasisSpec(field.family, field.strain_selector, field.basis_order)
