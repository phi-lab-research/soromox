"""Physical properties of links, joint motions and attached bodies in SI units."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from math import isclose, isfinite
from typing import Literal

import numpy as np

from .frames import (
    Frame,
    FrameBinding,
    Matrix3,
    Transform,
    Vector3,
    _FrameOwner,
    _vector,
)

_ZERO = (0.0, 0.0, 0.0)
_ZERO_TENSOR = (_ZERO, _ZERO, _ZERO)


def _positive(value, name: str) -> float:
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


@dataclass(frozen=True, slots=True)
class CrossSection:
    """Uniform rod section dimensions in meters."""

    shape: Literal["circular", "rectangular"]
    dimensions: tuple[float, ...]

    def __post_init__(self):
        sizes = {"circular": 1, "rectangular": 2}
        if self.shape not in sizes:
            raise ValueError("Unknown section shape")
        dims = _vector(self.dimensions, sizes[self.shape], "section dimensions")
        if min(dims) <= 0:
            raise ValueError("Section dimensions must be positive")
        object.__setattr__(self, "dimensions", dims)

    @classmethod
    def circular(cls, *, radius: float) -> CrossSection:
        return cls("circular", (radius,))

    @classmethod
    def rectangular(cls, *, height: float, width: float) -> CrossSection:
        return cls("rectangular", (height, width))


@dataclass(frozen=True, slots=True)
class IsotropicMaterial:
    """Young's modulus in Pa and dimensionless Poisson ratio."""

    young_modulus: float
    poisson_ratio: float

    def __post_init__(self):
        object.__setattr__(
            self, "young_modulus", _positive(self.young_modulus, "young_modulus")
        )
        ratio = float(self.poisson_ratio)
        if not -1 < ratio < 0.5:
            raise ValueError("Poisson ratio must be in (-1, 0.5)")
        object.__setattr__(self, "poisson_ratio", ratio)


def diagonal_inertia(xx: float, yy: float, zz: float) -> Matrix3:
    """Central tensor in principal axes, in kg m²."""
    return ((xx, 0.0, 0.0), (0.0, yy, 0.0), (0.0, 0.0, zz))


def _central_inertia(mass: float, tensor: Matrix3) -> Matrix3:
    if not isfinite(mass) or mass < 0:
        raise ValueError("Mass must be finite and nonnegative")
    matrix = np.asarray(tensor, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 3 x 3 inertia tensor")
    scale = np.max(np.abs(matrix))
    if not mass and scale:
        raise ValueError("Zero mass requires zero inertia")
    if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12 * scale):
        raise ValueError("Inertia must be symmetric")
    if scale:
        # Normalize so tiny sensors and large bodies use the same relative tolerance.
        a, b, c = np.linalg.eigvalsh(matrix / scale)
        if a < -1e-12 or a + b < c - 1e-12:
            raise ValueError(
                "Principal inertias must be nonnegative and satisfy the triangle inequality"
            )
    return tuple(map(tuple, matrix.tolist()))


@dataclass(frozen=True, slots=True, eq=False)
class InertiaSpec:
    """Additional rigid mass, COM in its mounting frame and tensor about the COM."""

    name: str
    frame: Frame
    mass: float
    com: Vector3 = _ZERO
    inertia_com: Matrix3 = _ZERO_TENSOR

    def __post_init__(self):
        if (
            not isinstance(self.frame, Frame)
            or self.frame.binding is FrameBinding.WORLD
        ):
            raise ValueError("Mount inertia on a link or joint anchor")
        self.frame._validate_attachment()
        object.__setattr__(self, "mass", float(self.mass))
        object.__setattr__(self, "com", _vector(self.com, 3, "com"))
        object.__setattr__(
            self, "inertia_com", _central_inertia(self.mass, self.inertia_com)
        )


@dataclass(frozen=True, slots=True, eq=False, init=False)
class LinkSpec(_FrameOwner):
    """A rod with distributed mass or a body with prescribed mass properties.

    Rod rigidity is chosen during spatial discretization. Link identity is
    independent of its name and values, so identical parts can coexist.
    """

    _bindings = (
        FrameBinding.BASE,
        FrameBinding.TIP,
        FrameBinding.ABSCISSA,
        FrameBinding.FRACTION,
        FrameBinding.CHORD,
    )

    name: str
    length: float | None
    density: float | None
    section: CrossSection | None
    material: IsotropicMaterial | None
    reference_strain: tuple[float, ...] | None
    strain_plane: str | None
    mass: float | None
    com: Vector3 | None
    inertia_com: Matrix3 | None
    tip_transform: Transform | None

    def __init__(
        self,
        name: str,
        *,
        length: float | None = None,
        density: float | None = None,
        section: CrossSection | None = None,
        material: IsotropicMaterial | None = None,
        reference_strain=None,
        strain_plane: Literal["xy"] | None = None,
        mass: float | None = None,
        com: Vector3 | None = None,
        inertia_com: Matrix3 | None = None,
        tip: Transform | Vector3 | None = None,
    ):
        if length is not None:
            if any(v is not None for v in (mass, com, inertia_com, tip)):
                raise ValueError("A rod derives its mass and tip from geometry")
            if (
                density is None
                or not isinstance(section, CrossSection)
                or not isinstance(material, IsotropicMaterial)
            ):
                raise ValueError("A rod requires density, section and material")
            length = _positive(length, "length")
            density = _positive(density, "density")
            if reference_strain is None:
                reference_strain = (0, 0, 0, 1, 0, 0)
            reference_strain = _vector(reference_strain, 6, "reference_strain")
            if strain_plane not in (None, "xy") or (
                strain_plane == "xy" and any(reference_strain[i] for i in (0, 1, 5))
            ):
                raise ValueError(
                    "Invalid strain_plane or incompatible reference strain"
                )
        else:
            if any(
                v is not None
                for v in (density, section, material, reference_strain, strain_plane)
            ):
                raise ValueError("A rod requires length")
            if mass is None or inertia_com is None:
                raise ValueError("A body requires mass and inertia_com")
            mass = float(mass)
            com = _vector(_ZERO if com is None else com, 3, "com")
            inertia_com = _central_inertia(mass, inertia_com)
            if not isinstance(tip, Transform):
                tip = Transform(xyz=_ZERO if tip is None else tip)

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "density", density)
        object.__setattr__(self, "section", section)
        object.__setattr__(self, "material", material)
        object.__setattr__(self, "reference_strain", reference_strain)
        object.__setattr__(self, "strain_plane", strain_plane)
        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "com", com)
        object.__setattr__(self, "inertia_com", inertia_com)
        object.__setattr__(self, "tip_transform", tip)

    @property
    def base(self) -> Frame:
        return Frame(self, FrameBinding.BASE)

    @property
    def tip(self) -> Frame:
        return Frame(self, FrameBinding.TIP)

    def frame(self, *, s=None, fraction=None, offset_yz=(0.0, 0.0)) -> Frame:
        """Locate material by reference distance s in meters or by rest length fraction."""
        if (s is None) == (fraction is None):
            raise ValueError("Specify exactly one of s or fraction")
        binding = FrameBinding.FRACTION if s is None else FrameBinding.ABSCISSA
        y, z = _vector(offset_yz, 2, "offset_yz")
        return Frame(
            self,
            binding,
            fraction if s is None else s,
            local_transform=Transform(xyz=(0.0, y, z)),
        )


_SCALAR = ("revolute", "prismatic", "screw")


@dataclass(frozen=True, slots=True, eq=False)
class JointSpec(_FrameOwner):
    """One connection or a scalar motion in an ordered compound joint.

    Mounts map joint coordinates into the parent and child endpoint frames.
    The relative pose is parent_xform @ motion @ child_xform.inverse().
    """

    _bindings = (FrameBinding.PARENT_ANCHOR, FrameBinding.CHILD_ANCHOR)

    name: str
    kind: Literal[
        "fixed", "revolute", "prismatic", "screw", "free", "planar", "compound"
    ]
    _: KW_ONLY
    parent_xform: Transform = Transform()
    child_xform: Transform = Transform()
    motions: tuple[JointSpec, ...] = ()
    axis: Vector3 | None = None
    pitch: float | None = None
    limits: tuple[float, float] | None = None
    rest: float = 0.0
    initial_position: float = 0.0
    initial_velocity: float = 0.0
    stiffness: float = 0.0
    damping: float = 0.0
    armature: float = 0.0

    def __post_init__(self):
        if not isinstance(self.parent_xform, Transform) or not isinstance(
            self.child_xform, Transform
        ):
            raise TypeError("Joint anchors require Transform values")
        object.__setattr__(self, "motions", tuple(self.motions))
        if self.kind == "compound":
            if len(self.motions) < 2 or len(set(self.motions)) != len(self.motions):
                raise ValueError(
                    "A compound joint requires at least two distinct motions"
                )
            for motion in self.motions:
                if not isinstance(motion, JointSpec) or motion.kind not in _SCALAR:
                    raise ValueError("Compound motions must be scalar joints")
                if motion.parent_xform != motion.child_xform:
                    raise ValueError(
                        "A compound motion requires matching pivot transforms"
                    )
        elif self.motions:
            raise ValueError("Only compound joints accept motions")
        elif self.kind not in (*_SCALAR, "fixed", "free", "planar"):
            raise ValueError("Unknown joint kind")

        for key in (
            "rest",
            "initial_position",
            "initial_velocity",
            "stiffness",
            "damping",
            "armature",
        ):
            value = float(getattr(self, key))
            if not isfinite(value) or (self.kind not in _SCALAR and value):
                raise ValueError(f"Invalid {key} for {self.kind}")
            object.__setattr__(self, key, value)
        if min(self.stiffness, self.damping, self.armature) < 0:
            raise ValueError(
                "Joint stiffness, damping and armature must be nonnegative"
            )
        if self.kind not in _SCALAR:
            if any(v is not None for v in (self.axis, self.pitch, self.limits)):
                raise ValueError("Only scalar motions accept an axis, pitch or limits")
            return

        axis = _vector(self.axis, 3, "axis")
        if not isclose(np.linalg.norm(axis), 1.0, rel_tol=1e-7):
            raise ValueError("Motion requires a unit axis")
        object.__setattr__(self, "axis", axis)
        if self.kind == "screw":
            if self.pitch is None or not isfinite(float(self.pitch)):
                raise ValueError("A screw requires finite pitch in meters per radian")
            object.__setattr__(self, "pitch", float(self.pitch))
        elif self.pitch is not None:
            raise ValueError("Only a screw accepts pitch")
        if self.limits is not None:
            lower, upper = _vector(self.limits, 2, "limits")
            if lower >= upper:
                raise ValueError("Limits must be increasing")
            object.__setattr__(self, "limits", (lower, upper))

    @classmethod
    def fixed(cls, name="fixed", **kwargs) -> JointSpec:
        return cls(name, "fixed", **kwargs)

    @classmethod
    def free(cls, name="free", **kwargs) -> JointSpec:
        return cls(name, "free", **kwargs)

    @classmethod
    def planar(cls, name="planar", **kwargs) -> JointSpec:
        return cls(name, "planar", **kwargs)

    @classmethod
    def revolute(cls, name: str, *, axis: Vector3, **kwargs) -> JointSpec:
        return cls(name, "revolute", axis=axis, **kwargs)

    @classmethod
    def prismatic(cls, name: str, *, axis: Vector3, **kwargs) -> JointSpec:
        return cls(name, "prismatic", axis=axis, **kwargs)

    @classmethod
    def screw(cls, name: str, *, axis: Vector3, pitch: float, **kwargs) -> JointSpec:
        return cls(name, "screw", axis=axis, pitch=pitch, **kwargs)

    @classmethod
    def compound(cls, name: str, *, motions, **kwargs) -> JointSpec:
        return cls(name, "compound", motions=tuple(motions), **kwargs)

    @property
    def parent_anchor(self) -> Frame:
        return Frame(self, FrameBinding.PARENT_ANCHOR)

    @property
    def child_anchor(self) -> Frame:
        return Frame(self, FrameBinding.CHILD_ANCHOR)
