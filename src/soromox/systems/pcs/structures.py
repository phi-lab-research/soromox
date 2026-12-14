__all__ = [
    "PCSStructure",
    "PlanarPCSStructure",
    "PlanarHSAStructure",
    "ISupportStructure",
]

from typing import Any

import equinox as eqx
from jax import Array
from jax import numpy as jnp

from soromox.systems._strain_components import (
    PLANAR,
    SPATIAL,
    validate_strain_components,
)

StrainComponents = tuple[str, ...] | tuple[tuple[str, ...], ...]


def _validate_selection(
    selection: StrainComponents | None, allowed: tuple[str, ...]
) -> None:
    """Check either one shared tuple or a tuple for each segment.

    Args:
        selection: Shared or individual component names, or all components.
        allowed: Physical strain names in canonical order.
    """
    if selection is None:
        return
    if isinstance(selection, tuple) and selection and isinstance(selection[0], tuple):
        for names in selection:
            validate_strain_components(names, allowed)
    else:
        validate_strain_components(selection, allowed)


def segment_components(
    selection: StrainComponents | None, count: int, allowed: tuple[str, ...]
) -> tuple[tuple[str, ...], ...]:
    """Expand a validated selection once the number of PCS segments is known.

    Args:
        selection: Component names from the structure.
        count: Number of constant strain segments.
        allowed: Physical strain names in canonical order.

    Returns:
        One tuple of active components per segment.
    """
    if selection is None:
        return (allowed,) * count
    if not selection or isinstance(selection[0], str):
        return (selection,) * count
    if len(selection) != count:
        raise ValueError(
            f"strain_components must specify one tuple per PCS segment. Expected {count}, got {len(selection)}."
        )
    return selection


def strain_mask(
    selection: StrainComponents | None, count: int, *, planar: bool
) -> Array:
    """Build the flattened Boolean mask used by the PCS basis.

    Args:
        selection: Component names from the structure.
        count: Number of constant strain segments.
        planar: Whether to use the three planar strain rows.

    Returns:
        Active strain rows in segment order.
    """
    allowed = PLANAR if planar else SPATIAL
    groups = segment_components(selection, count, allowed)
    return jnp.asarray(
        [name in group for group in groups for name in allowed], dtype=bool
    )


def _tolist(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _int_tuple(value: Any, *, name: str) -> tuple[int, ...]:
    value = _tolist(value)
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        return (int(value),)
    return tuple(int(entry) for entry in value)


def _bool_tuple(value: Any, *, name: str) -> tuple[bool, ...]:
    value = _tolist(value)
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        return (bool(value),)
    return tuple(bool(entry) for entry in value)


def _pcs_segment_counts(
    value: Any,
) -> tuple[int, ...] | None:
    if value is None:
        return None
    return _int_tuple(value, name="pcs_segment_counts")


def _rigid_segment_selector(value: Any) -> tuple[bool, ...] | None:
    if value is None:
        return None
    value = _tolist(value)
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise TypeError("rigid_segment_selector must be a boolean sequence.")
    return tuple(bool(entry) for entry in value)


class PCSStructure(eqx.Module):
    """Static spatial PCS layout that determines JAX compilation structure.

    Attributes:
        num_gauss_points: Number of Gauss points per constant-strain link.
        strain_components: Canonical names shared by all segments or one tuple
            per segment. ``None`` activates all components and ``()`` fixes the strain.
        scale_rotational_basis_by_length: Whether rotational strain coordinates
            are normalized by their link length.
    """

    num_gauss_points: int = eqx.field(static=True, default=5)
    strain_components: StrainComponents | None = eqx.field(static=True, default=None)
    scale_rotational_basis_by_length: bool = eqx.field(static=True, default=False)

    def __check_init__(self) -> None:
        """Validate the strain layout before constructing a robot."""
        _validate_selection(self.strain_components, SPATIAL)


class PlanarPCSStructure(eqx.Module):
    """Static planar PCS layout.

    Attributes:
        num_gauss_points: Number of Gauss points per constant-strain link.
        strain_components: Canonical names shared by all segments or one tuple
            per segment. ``None`` activates all components and ``()`` fixes the strain.
        scale_rotational_basis_by_length: Whether the rotational strain
            coordinate is normalized by its link length.
    """

    num_gauss_points: int = eqx.field(static=True, default=5)
    strain_components: StrainComponents | None = eqx.field(static=True, default=None)
    scale_rotational_basis_by_length: bool = eqx.field(static=True, default=False)

    def __check_init__(self) -> None:
        """Validate the strain layout before constructing a robot."""
        _validate_selection(self.strain_components, PLANAR)


class PlanarHSAStructure(eqx.Module):
    """Static numerical layout choices for planar HSA PCS systems."""

    num_gauss_points: int = eqx.field(static=True, default=5)
    strain_components: StrainComponents | None = eqx.field(static=True, default=None)
    consider_underactuation: bool = eqx.field(static=True, default=True)
    consider_hysteresis: bool = eqx.field(static=True, default=False)
    eps: float = eqx.field(static=True, default=1e-6)

    def __check_init__(self) -> None:
        """Validate the strain layout before constructing a robot."""
        _validate_selection(self.strain_components, PLANAR)


class ISupportStructure(PCSStructure):
    """Static I-SUPPORT PCS layout.

    ``pcs_segment_counts`` defines how many constant-strain PCS segments are
    used for each physical pneumatic segment, in pneumatic-segment order. A
    scalar count applies the same count to every pneumatic segment. Child
    lengths live in ``ISupportParams.pcs_segment_lengths``.

    ``rigid_segment_selector`` has one entry per physical segment in
    ``ISupportParams``. ``True`` marks a rigid segment and ``False`` a pneumatic
    segment. When omitted, segment types alternate from a rigid segment at index
    zero. The ``strain_components`` selection applies to the expanded PCS layout.
    Rigid connectors always have zero active strain components.

    Attributes:
        pcs_segment_counts: Optional number of PCS subdivisions for each
            pneumatic segment. A one-element tuple is broadcast.
        rigid_segment_selector: Optional physical-segment mask in which
            ``True`` denotes a rigid connector.
    """

    pcs_segment_counts: tuple[int, ...] | None = eqx.field(
        static=True, default=None, converter=_pcs_segment_counts
    )
    rigid_segment_selector: tuple[bool, ...] | None = eqx.field(
        static=True, default=None, converter=_rigid_segment_selector
    )
