"""Transverse route offsets in the material frame of one rod."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import cos, pi, sin
from typing import cast

from ...._validation import _as_vector, _finite, _positive_scalar, _validate_identity
from ....parameters import FieldSpec, _fields

_Pair = tuple[float, float]


@dataclass(frozen=True, slots=True)
class _Linear:
    """Store a material offset and its slope from the entrance."""

    intercept_yz: _Pair
    slope_yz: _Pair


@dataclass(frozen=True, slots=True)
class _PiecewiseLinear:
    """Store offsets at successive normalized span positions."""

    knots: tuple[float, ...]
    offsets_yz: tuple[_Pair, ...]


@dataclass(frozen=True, slots=True)
class _Helical:
    """Store a signed winding about the material x axis."""

    radius: float
    pitch: float | None
    phase: float
    turns: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CustomProfile:
    """Declare a custom transverse offset along a span.

    Args:
        name: Registered routing profile name.
        version: Exact routing profile version.
        parameters: Ordered physical parameter fields.
        start_yz: Declared entrance offset in material y and z [m].
        end_yz: Declared exit offset [m] at the authored span length.
        breakpoints: Strictly increasing interior fractions for integration.
        derivative_order: Number of spatial derivatives available on smooth parts.
        evaluate: Host callback of normalized span fraction and parameter fields.
            Return the transverse offset and its derivative per unit fraction [m].
            The runtime samples this function once when binding a route.

    Raises:
        ValueError: If the name or version is blank, parameter fields are invalid,
            or offsets, split points or derivative order are invalid.
    """

    name: str
    """Identifier in the routing profile registry."""
    version: str
    """Required version of this routing profile."""
    parameters: tuple[FieldSpec, ...] = ()
    """Physical parameter values in declaration order."""
    start_yz: _Pair
    """Entrance offset [m]."""
    end_yz: _Pair
    """Exit offset [m]."""
    breakpoints: tuple[float, ...] = ()
    """Interior span fractions at which the profile changes expression."""
    derivative_order: int = 1
    """Spatial derivative order available on each smooth interval."""

    evaluate: Callable[[float, tuple[FieldSpec, ...]], tuple[_Pair, _Pair]] | None = (
        None
    )
    """Versioned evaluator supplied with this profile, or None for metadata only."""

    def __post_init__(self) -> None:
        """Validate the declared endpoints and smooth intervals."""
        _validate_identity(self.name, self.version)
        object.__setattr__(self, "parameters", _fields(self.parameters))
        for key in ("start_yz", "end_yz"):
            object.__setattr__(self, key, _as_vector(getattr(self, key), 2, key))
        if self.evaluate is not None:
            for fraction, expected in ((0.0, self.start_yz), (1.0, self.end_yz)):
                offset, _ = self.sample(fraction)
                if any(
                    abs(x - y) > 1.0e-12 for x, y in zip(offset, expected, strict=True)
                ):
                    raise ValueError(
                        "Custom profile endpoint disagrees with the declared offset"
                    )
        knots = tuple(float(x) for x in self.breakpoints)
        _check_knots((0.0, *knots, 1.0))
        object.__setattr__(self, "breakpoints", knots)
        if type(self.derivative_order) is not int or self.derivative_order not in (
            1,
            2,
        ):
            raise ValueError("Expected one or two spatial derivatives")

    def sample(self, fraction: float) -> tuple[_Pair, _Pair]:
        """Evaluate the normalized material profile on the host.

        Args:
            fraction: Fraction along the span from its entrance.

        Returns:
            Offset and derivative with respect to fraction.

        Raises:
            ValueError: If the evaluator is missing or the output is invalid.
        """
        if self.evaluate is None:
            raise ValueError("Missing custom profile evaluator")
        offset, slope = self.evaluate(fraction, self.parameters)
        return cast(_Pair, _as_vector(offset, 2, "offset")), cast(
            _Pair, _as_vector(slope, 2, "slope")
        )


def _check_knots(knots: tuple[float, ...]) -> None:
    """Validate the normalized partition of a prescribed span.

    Args:
        knots: Knot fractions including both endpoints.

    Raises:
        ValueError: If the knots fail to strictly increase from zero to one.
    """
    if (
        len(knots) < 2
        or knots[0] != 0
        or knots[-1] != 1
        or any(not a < b for a, b in zip(knots[:-1], knots[1:], strict=True))
    ):
        raise ValueError("Profile knots must strictly increase from 0 to 1")


@dataclass(frozen=True, slots=True, kw_only=True)
class PrescribedPath:
    """Follow a prescribed offset in the rod's local material axes.

    Args:
        profile: Custom profile declaration or a profile from a named factory.

    Raises:
        TypeError: If the profile type is unsupported.
    """

    profile: _Linear | _PiecewiseLinear | _Helical | CustomProfile
    """Offset description in increasing distance from the span entrance."""

    def __post_init__(self) -> None:
        """Require a known profile declaration."""
        if not isinstance(
            self.profile, (_Linear, _PiecewiseLinear, _Helical, CustomProfile)
        ):
            raise TypeError("Expected a prescribed profile")

    @classmethod
    def linear(
        cls, *, intercept_yz: _Pair, slope_yz: _Pair = (0.0, 0.0)
    ) -> PrescribedPath:
        """Prescribe a constant or linearly varying material offset.

        Args:
            intercept_yz: Entrance offset along material y and z [m].
            slope_yz: Offset change per meter from the entrance [m/m].

        Returns:
            A linear profile. Zero slope keeps the offset constant.

        Raises:
            ValueError: If either argument lacks two finite components.
        """
        return cls(
            profile=_Linear(
                cast(_Pair, _as_vector(intercept_yz, 2, "intercept_yz")),
                cast(_Pair, _as_vector(slope_yz, 2, "slope_yz")),
            )
        )

    @classmethod
    def piecewise_linear(
        cls, *, knots: Sequence[float], offsets_yz: Sequence[_Pair]
    ) -> PrescribedPath:
        """Interpolate material offsets between successive knots.

        Args:
            knots: Increasing fractions from zero to one along the span.
            offsets_yz: One transverse offset [m] per knot.

        Returns:
            A profile with a linear offset on each interval.

        Raises:
            ValueError: If the partition or offset data are invalid.
        """
        offsets = tuple(
            cast(_Pair, _as_vector(pair, 2, "offsets_yz")) for pair in offsets_yz
        )
        fractions = _as_vector(knots, len(offsets), "knots")
        _check_knots(fractions)
        return cls(profile=_PiecewiseLinear(fractions, offsets))

    @classmethod
    def helical(
        cls,
        *,
        radius: float,
        pitch: float | None = None,
        turns: float | None = None,
        phase: float = 0.0,
    ) -> PrescribedPath:
        """Wind around the local backbone with a fixed pitch or turn count.

        Args:
            radius: Positive radial distance [m].
            pitch: Signed distance per turn [m], measured along the span.
            turns: Signed number of turns preserved when the link length changes.
            phase: Entrance angle from material +y toward +z [rad].

        Returns:
            A helix parameterized by exactly one of pitch and turns.

        Raises:
            ValueError: If the radius, pitch or phase is invalid.
        """
        radius = _positive_scalar(radius, "radius")
        if (turns is None) == (pitch is None):
            raise ValueError("Specify exactly one of pitch and turns")
        if turns is not None:
            turns = _finite(turns, "turns")
            if not turns:
                raise ValueError("Helix turns must be nonzero")
            return cls(profile=_Helical(radius, None, _finite(phase, "phase"), turns))
        pitch = _finite(pitch, "pitch")
        if not pitch:
            raise ValueError("Helix pitch must be nonzero")
        return cls(profile=_Helical(radius, pitch, _finite(phase, "phase")))

    def _endpoints(self, length: float) -> tuple[_Pair, _Pair]:
        """Compute endpoint offsets for host validation only.

        Args:
            length: Positive reference distance from entrance to exit [m].

        Returns:
            Ordered transverse offsets [m] for the entrance and exit.
        """
        p = self.profile
        if isinstance(p, _Linear):
            y, z = p.intercept_yz
            dy, dz = p.slope_yz
            return p.intercept_yz, (y + length * dy, z + length * dz)
        if isinstance(p, _PiecewiseLinear):
            return p.offsets_yz[0], p.offsets_yz[-1]
        if isinstance(p, _Helical):
            end = p.phase + 2 * pi * (
                p.turns if p.turns is not None else length / p.pitch
            )
            return (p.radius * cos(p.phase), p.radius * sin(p.phase)), (
                p.radius * cos(end),
                p.radius * sin(end),
            )
        return p.start_yz, p.end_yz
