"""Shared isotropic material construction and optimization parameters."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from soromox.systems.params import BaseSystemParams, _as_eager_numpy

__all__ = [
    "IsotropicMaterialParams",
    "IsotropicMaterial",
    "SectionalLinearMaterial",
    "shear_modulus_from_poisson_ratio",
]


def shear_modulus_from_poisson_ratio(
    young_modulus: Array | float,
    poisson_ratio: Array | float,
) -> Array:
    """Compute the shear modulus of an isotropic material.

    Args:
        young_modulus: Young's modulus ``E`` as a scalar or array.
        poisson_ratio: Poisson's ratio ``nu`` as a scalar or array broadcastable
            with ``young_modulus``.

    Returns:
        The shear modulus ``G = E / (2 (1 + nu))`` with the broadcasted input
        shape.
    """
    young = jnp.asarray(young_modulus)
    poisson = jnp.asarray(poisson_ratio)
    return young / (2.0 * (1.0 + poisson))


class IsotropicMaterialParams(BaseSystemParams):
    """Caller-owned isotropic material variables.

    These values are construction and optimization variables rather than
    canonical robot runtime parameters. Pass an instance to
    ``link_matrices_from_material`` or ``with_isotropic_material`` to map it to
    generalized link matrices.

    Attributes:
        young_modulus: Scalar or per-link Young's modulus values.
        shear_modulus: Optional scalar or per-link shear modulus values.
            Exactly one of ``shear_modulus`` and ``poisson_ratio`` must be
            provided.
        poisson_ratio: Optional scalar or per-link Poisson-ratio values.
        material_damping_coefficient: Optional scalar or per-link isotropic
            material damping values. ``None`` disables material damping.

    The presence of ``shear_modulus``, ``poisson_ratio``, and
    ``material_damping_coefficient`` is part of the PyTree structure. JIT-compiled
    functions therefore specialize on the chosen stiffness parameterization and
    on whether material damping is active, while the numeric arrays remain
    differentiable leaves.
    """

    young_modulus: Array
    shear_modulus: Array | None = None
    poisson_ratio: Array | None = None
    material_damping_coefficient: Array | None = None

    def __check_init__(self) -> None:
        for name in (
            "young_modulus",
            "shear_modulus",
            "poisson_ratio",
            "material_damping_coefficient",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, jnp.asarray(value))
        self.validate_for_update()

    def _normalize_replacement(self, name: str, value: object) -> object:
        """Normalize replacement material values to JAX arrays."""
        if (
            name
            in (
                "young_modulus",
                "shear_modulus",
                "poisson_ratio",
                "material_damping_coefficient",
            )
            and value is not None
        ):
            return jnp.asarray(value)
        return value

    def validate_structure(self) -> None:
        """Validate the material parameterization and static array layout.

        Returns:
            None.

        Raises:
            ValueError: If both or neither of ``shear_modulus`` and
                ``poisson_ratio`` are provided; any active material field has
                more than one dimension; or a one-dimensional field is empty.
        """
        if (self.shear_modulus is None) == (self.poisson_ratio is None):
            raise ValueError("Provide exactly one of shear_modulus and poisson_ratio.")

        for name in (
            "young_modulus",
            "shear_modulus",
            "poisson_ratio",
            "material_damping_coefficient",
        ):
            field_value = getattr(self, name)
            if field_value is None:
                continue
            value = jnp.asarray(field_value)
            if value.ndim > 1:
                raise ValueError(f"{name} must be scalar or one-dimensional.")
            if value.ndim == 1 and value.shape[0] < 1:
                raise ValueError(f"{name} must not be empty.")

    def validate_values(self) -> None:
        """Validate eager material physical values.

        Returns:
            None.

        Raises:
            ValueError: If either modulus is non-finite or not strictly
                positive; Poisson's ratio is outside ``(-1, 0.5)``; or the
                material damping coefficient is non-finite or negative.
        """
        for name in (
            "young_modulus",
            "shear_modulus",
            "poisson_ratio",
            "material_damping_coefficient",
        ):
            field_value = getattr(self, name)
            if field_value is None:
                continue
            value = _as_eager_numpy(field_value)
            finite = bool(np.all(np.isfinite(value)))
            if name == "material_damping_coefficient":
                valid_domain = bool(np.all(value >= 0.0))
            elif name == "poisson_ratio":
                valid_domain = bool(np.all((value > -1.0) & (value < 0.5)))
            else:
                valid_domain = bool(np.all(value > 0.0))
            if not finite:
                raise ValueError(f"{name} must contain only finite values.")
            if not valid_domain:
                if name == "material_damping_coefficient":
                    qualifier = "nonnegative"
                elif name == "poisson_ratio":
                    qualifier = "greater than -1 and less than 0.5"
                else:
                    qualifier = "strictly positive"
                raise ValueError(f"{name} must be {qualifier}.")

    def _resolved_shear_modulus(self) -> Array:
        """Return the supplied or Poisson-ratio-derived shear modulus."""
        if self.shear_modulus is not None:
            return self.shear_modulus
        assert self.poisson_ratio is not None
        return shear_modulus_from_poisson_ratio(self.young_modulus, self.poisson_ratio)

    def broadcast(self, num_links: int) -> IsotropicMaterialParams:
        """Broadcast scalar material fields to one value per link.

        Args:
            num_links: Number of links in the target robot.

        Returns:
            A new material PyTree whose active fields all have shape
            ``(num_links,)``. Inactive optional fields remain ``None``.

        Raises:
            ValueError: If a non-scalar field does not have shape
                ``(num_links,)``.
        """

        def broadcast_one(name: str) -> Array | None:
            field_value = getattr(self, name)
            if field_value is None:
                return None
            value = jnp.asarray(field_value)
            if value.ndim == 0:
                return jnp.full((num_links,), value)
            if value.shape != (num_links,):
                raise ValueError(
                    f"{name} must be scalar or have shape ({num_links},), "
                    f"got {value.shape}."
                )
            return value

        return IsotropicMaterialParams(
            young_modulus=broadcast_one("young_modulus"),
            shear_modulus=broadcast_one("shear_modulus"),
            poisson_ratio=broadcast_one("poisson_ratio"),
            material_damping_coefficient=broadcast_one("material_damping_coefficient"),
        )


class IsotropicMaterial(IsotropicMaterialParams):
    """Isotropic material for one continuum link, with scalar numeric leaves."""

    def validate_structure(self) -> None:
        """Validate static shapes and coordinate-layout constraints.

        Returns:
            None. Raises an exception if parameter shapes or static choices are invalid.
        """
        super().validate_structure()
        for name in (
            "young_modulus",
            "shear_modulus",
            "poisson_ratio",
            "material_damping_coefficient",
        ):
            value = getattr(self, name)
            if value is not None and value.ndim != 0:
                raise ValueError(f"{name} must be scalar for a link material.")


class SectionalLinearMaterial(BaseSystemParams):
    """Physical elastic and viscous operators in angular-first strain coordinates.

    Both operators have shape (6, 6), are symmetric positive semidefinite, and
    act on physical strain increments/rates. They are independent of geometry;
    use IsotropicMaterial when geometry should determine sectional stiffness.
    """

    elastic: Array
    viscous: Array | None = None

    def __check_init__(self) -> None:
        """Normalize parameter leaves and validate the resulting component.

        Returns:
            None. Normalizes numeric leaves and validates the resulting parameters.
        """
        object.__setattr__(self, "elastic", jnp.asarray(self.elastic))
        object.__setattr__(
            self,
            "viscous",
            jnp.zeros_like(self.elastic)
            if self.viscous is None
            else jnp.asarray(self.viscous),
        )
        self.validate_for_update()

    def _normalize_replacement(self, name, value):
        """Normalize a replacement parameter leaf.

        Args:
            name: Parameter field name.
            value: Replacement value to normalize before validation.

        Returns:
            Normalized replacement value suitable for the parameter PyTree.
        """
        return jnp.asarray(value)

    def validate_structure(self) -> None:
        """Validate static shapes and coordinate-layout constraints.

        Returns:
            None. Raises an exception if parameter shapes or static choices are invalid.
        """
        if self.elastic.shape != (6, 6) or self.viscous.shape != (6, 6):
            raise ValueError("Sectional operators must have shape (6, 6).")

    def validate_values(self) -> None:
        """Validate physical values on eager arrays.

        Returns:
            None. Raises an exception if eager physical values violate their domains.
        """
        for name in ("elastic", "viscous"):
            value = _as_eager_numpy(getattr(self, name))
            if not np.all(np.isfinite(value)) or not np.allclose(value, value.T):
                raise ValueError(f"{name} must be finite and symmetric.")
            eig = np.linalg.eigvalsh(value)
            tolerance = (
                60
                * np.finfo(np.result_type(value.dtype, np.float32)).eps
                * np.max(np.abs(eig))
            )
            if np.min(eig) < -tolerance:
                raise ValueError(f"{name} must be positive semidefinite.")


def sectional_material_operators(
    material, geometry, outer, inner, law, *, compact=False
):
    """Evaluate physical elastic and viscous strain operators for a section.

    Args:
        material: Scalar isotropic material or explicit sectional linear law.
        geometry: Cross-section geometry tag.
        outer: Outer dimensions in metres, shape ``(..., dimension_count)``.
        inner: Optional cavity dimensions with the same shape as ``outer``.
        law: Rod constitutive assumptions for shear and torsion.
        compact: Store isotropic diagonals as ``(..., 6, 1)`` to avoid expanding zeros.

    Returns:
        Elastic and viscous matrices in angular-first physical strain coordinates.
        Each has shape ``(..., 6, 6)`` or ``(..., 6, 1)`` for compact isotropic
        diagonals. Link length and basis projection are applied separately.
    """
    shape = outer.shape[:-1] + (6, 6)
    if isinstance(material, SectionalLinearMaterial):
        return (
            jnp.broadcast_to(material.elastic, shape),
            jnp.broadcast_to(material.viscous, shape),
        )
    if not isinstance(material, IsotropicMaterial):
        raise TypeError(
            "material must be IsotropicMaterial or SectionalLinearMaterial."
        )
    shear = material._resolved_shear_modulus()
    poisson = material.young_modulus / (2 * shear) - 1
    young, shear_diagonal, damping = law.material_diagonals(
        geometry, outer, inner, poisson_ratio=poisson
    )
    elastic = material.young_modulus * young + shear * shear_diagonal
    coefficient = material.material_damping_coefficient
    viscous = (0.0 if coefficient is None else coefficient) * damping
    if compact:
        return elastic[..., None], viscous[..., None]
    identity = jnp.eye(6, dtype=elastic.dtype)
    return elastic[..., :, None] * identity, viscous[..., :, None] * identity
