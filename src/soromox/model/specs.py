"""Physical properties of links, joint motions and attached bodies in SI units."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from math import isclose, isfinite
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._validation import _as_vector, _positive_scalar
from .constitutive_laws import RodConstitutiveLaw
from .cross_sections import (
    CrossSection,
    CrossSectionProfile,
)
from .frames import (
    Frame,
    FrameBinding,
    Matrix3,
    Transform,
    Vector3,
    _FrameOwner,
)
from .materials import IsotropicMaterial, MaterialProfile, SectionalLinearMaterial
from .quadrature import _integer
from .strain_basis import _COMPONENTS

_ZERO = (0.0, 0.0, 0.0)
_ZERO_TENSOR = (_ZERO, _ZERO, _ZERO)


def diagonal_inertia(xx: float, yy: float, zz: float) -> Matrix3:
    """Construct a central inertia tensor in principal axes.

    Args:
        xx: Moment about the local x axis [kg·m²].
        yy: Moment about the local y axis [kg·m²].
        zz: Moment about the local z axis [kg·m²].

    Returns:
        A diagonal (3, 3) tensor [kg·m²]. The body specification validates
        the principal moments together with the mass.
    """
    return ((xx, 0.0, 0.0), (0.0, yy, 0.0), (0.0, 0.0, zz))


def _validate_inertia_com(mass: float, inertia_com: ArrayLike) -> Matrix3:
    """Check that a mass and its central inertia are physically admissible.

    Args:
        mass: Body mass [kg].
        inertia_com: Central inertia tensor [kg·m²], shape (3, 3).

    Returns:
        An immutable copy of the tensor in the supplied axes.

    Raises:
        ValueError: If mass or tensor entries are invalid, the tensor is
            asymmetric or its principal moments violate the triangle inequality.
    """
    if not isfinite(mass) or mass < 0:
        raise ValueError("Mass must be finite and nonnegative")
    matrix = np.asarray(inertia_com, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 3 x 3 inertia tensor")
    scale = np.max(np.abs(matrix))
    if not mass and scale:
        raise ValueError("Zero mass requires zero inertia")
    if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12 * scale):
        raise ValueError("Inertia must be symmetric")
    if scale:
        # Normalize so tiny sensors and large bodies use the same relative tolerance.
        smallest, middle, largest = np.linalg.eigvalsh(matrix / scale)
        if smallest < -1e-12 or smallest + middle < largest - 1e-12:
            raise ValueError(
                "Principal inertias must be nonnegative and satisfy the "
                "triangle inequality"
            )
    return tuple(map(tuple, matrix.tolist()))


@dataclass(frozen=True, slots=True, eq=False)
class InertiaSpec:
    """Attach a rigid mass to a link or to one side of a joint.

    Args:
        name: Body name for diagnostics.
        frame: Mounting frame with one point per world.
        mass: Nonnegative mass [kg].
        com: Center of mass relative to the mount [m]. Defaults to the origin.
        inertia_com: Central inertia [kg·m²]. Defaults to a point mass.

    Raises:
        ValueError: If the frame is fixed to the world, has a sample axis or
            the mass properties are invalid.
    """

    name: str
    """Name of the attached body."""
    frame: Frame
    """Frame in which both mass properties are expressed."""
    mass: float
    """Concentrated mass [kg]."""
    _: KW_ONLY
    com: Vector3 = _ZERO
    """Center of mass in mounting axes [m], shape (3,)."""
    inertia_com: Matrix3 = _ZERO_TENSOR
    """Tensor about the center of mass in mounting axes [kg·m²], shape (3, 3)."""

    def __post_init__(self) -> None:
        """Check the mounting frame and freeze the mass properties."""
        if (
            not isinstance(self.frame, Frame)
            or self.frame.binding is FrameBinding.WORLD
        ):
            raise ValueError("Mount inertia on a link or joint anchor")
        self.frame._validate_attachment()
        object.__setattr__(self, "mass", float(self.mass))
        object.__setattr__(self, "com", _as_vector(self.com, 3, "com"))
        object.__setattr__(
            self, "inertia_com", _validate_inertia_com(self.mass, self.inertia_com)
        )


@dataclass(frozen=True, slots=True, eq=False, init=False)
class LinkSpec(_FrameOwner):
    """Describe a rod with distributed mass or a body with prescribed inertia.

    Rod rigidity is chosen during spatial discretization. Link identity is
    independent of its name and values, so identical parts can coexist.
    """

    _frame_bindings: ClassVar[tuple[FrameBinding, ...]] = (
        FrameBinding.BASE,
        FrameBinding.TIP,
        FrameBinding.ABSCISSA,
        FrameBinding.FRACTION,
        FrameBinding.CHORD,
    )

    name: str
    """Link name for diagnostics."""
    length: float | None
    """Reference backbone length [m]."""
    density: float | None
    """Volumetric mass density [kg/m³]."""
    cross_section: CrossSection | CrossSectionProfile | None
    """Rod cross section in material axes."""
    material: IsotropicMaterial | SectionalLinearMaterial | MaterialProfile | None
    """Constitutive properties of the rod."""
    constitutive_law: RodConstitutiveLaw | None
    """Shear and torsion assumptions for isotropic material."""
    reference_strain: tuple[float, ...] | None
    """Reference curvature and twist [rad/m], then translational strain."""
    strain_plane: Literal["xy"] | None
    """Optional plane restriction in link coordinates."""
    mass: float | None
    """Prescribed body mass [kg]."""
    com: Vector3 | None
    """Body center of mass in base axes [m], shape (3,)."""
    inertia_com: Matrix3 | None
    """Prescribed inertia about the center of mass [kg·m²], shape (3, 3)."""
    tip_transform: Transform | None
    """Fixed body tip pose in base coordinates, or None for a rod."""

    def __init__(
        self,
        name: str,
        *,
        length: float | None = None,
        density: float | None = None,
        cross_section: CrossSection | CrossSectionProfile | None = None,
        material: IsotropicMaterial
        | SectionalLinearMaterial
        | MaterialProfile
        | None = None,
        constitutive_law: RodConstitutiveLaw | None = None,
        reference_strain: ArrayLike | None = None,
        strain_plane: Literal["xy"] | None = None,
        mass: float | None = None,
        com: Vector3 | None = None,
        inertia_com: ArrayLike | None = None,
        tip: Transform | Vector3 | None = None,
    ) -> None:
        """Define a link by its rod geometry or by its body mass properties.

        Args:
            name: Link name. Equal names may identify distinct links.
            length: Rod reference length [m]. Supplying it selects rod geometry.
            density: Rod density [kg/m³].
            cross_section: Cross section or profile perpendicular to the undeformed local x axis.
            material: Uniform elastic properties or a profile over link fractions.
            constitutive_law: Sectional corrections for isotropic material.
            reference_strain: Six components ordered as curvature and twist
                about x, y, z [rad/m], then translational strain along x, y, z.
                The default (0, 0, 0, 1, 0, 0) describes a straight rod.
            strain_plane: Use ``"xy"`` for bending about z and translation in xy.
            mass: Prescribed body mass [kg] when no rod geometry is supplied.
            com: Body center of mass in the base frame [m]. Defaults to zero.
            inertia_com: Central body tensor in the base axes [kg·m²].
            tip: Fixed tip pose or translation [m] for a body. Defaults to
                identity. The resulting pose is stored in ``tip_transform``.

        Returns:
            None. Store the validated rod or prescribed body properties.

        Raises:
            ValueError: If either description is incomplete, both are supplied,
                or a physical value or plane restriction is invalid.
        """
        if length is not None:
            if any(v is not None for v in (mass, com, inertia_com, tip)):
                raise ValueError("A rod derives its mass and tip from geometry")
            if (
                density is None
                or not isinstance(cross_section, (CrossSection, CrossSectionProfile))
                or not isinstance(
                    material,
                    (IsotropicMaterial, SectionalLinearMaterial, MaterialProfile),
                )
            ):
                raise ValueError("A rod requires density, cross section and material")
            if "stiffness" in material.parameter_names:
                if constitutive_law is not None:
                    raise ValueError(
                        "Prescribed sectional matrices already include constitutive corrections"
                    )
            else:
                if constitutive_law is None:
                    constitutive_law = RodConstitutiveLaw()
                if not isinstance(constitutive_law, RodConstitutiveLaw):
                    raise TypeError("Expected a RodConstitutiveLaw")
                constitutive_law.validate(cross_section)
            length = _positive_scalar(length, "length")
            density = _positive_scalar(density, "density")
            if reference_strain is None:
                reference_strain = (0, 0, 0, 1, 0, 0)
            reference_strain = _as_vector(reference_strain, 6, "reference_strain")
            if strain_plane not in (None, "xy") or (
                strain_plane == "xy" and any(reference_strain[i] for i in (0, 1, 5))
            ):
                raise ValueError(
                    "Invalid strain_plane or incompatible reference strain"
                )
        else:
            if any(
                v is not None
                for v in (
                    density,
                    cross_section,
                    material,
                    constitutive_law,
                    reference_strain,
                    strain_plane,
                )
            ):
                raise ValueError("A rod requires length")
            if mass is None or inertia_com is None:
                raise ValueError("A body requires mass and inertia_com")
            mass = float(mass)
            com = _as_vector(_ZERO if com is None else com, 3, "com")
            inertia_com = _validate_inertia_com(mass, inertia_com)
            if not isinstance(tip, Transform):
                tip = Transform(xyz=_ZERO if tip is None else tip)

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "density", density)
        object.__setattr__(self, "cross_section", cross_section)
        object.__setattr__(self, "material", material)
        object.__setattr__(self, "constitutive_law", constitutive_law)
        object.__setattr__(self, "reference_strain", reference_strain)
        object.__setattr__(self, "strain_plane", strain_plane)
        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "com", com)
        object.__setattr__(self, "inertia_com", inertia_com)
        object.__setattr__(self, "tip_transform", tip)

    @property
    def base(self) -> Frame:
        """Locate the link entrance.

        Returns:
            The rod entrance or the origin of the rigid body.
        """
        return Frame(self, FrameBinding.BASE)

    @property
    def tip(self) -> Frame:
        """Locate the link exit.

        Returns:
            The material frame at the rod end or the prescribed body tip.
        """
        return Frame(self, FrameBinding.TIP)

    def frame(
        self,
        *,
        s: ArrayLike | None = None,
        fraction: ArrayLike | None = None,
        offset_yz: tuple[float, float] = (0.0, 0.0),
    ) -> Frame:
        """Locate a point or a set of samples along the reference rod.

        Args:
            s: Reference abscissa [m] in [0, length]. Supply a scalar, (W,)
                for one point per world or (W, S) for query samples.
            fraction: Fraction of rest length in [0, 1], with the same shapes
                as ``s``. A leading size of one shares coordinates across worlds.
            offset_yz: Transverse displacement in local material axes [m].

        Returns:
            A frame preserving the choice of absolute or relative coordinate.

        Raises:
            ValueError: If this link lacks a backbone, the coordinates or offset
                are invalid, or the caller supplies both coordinates or neither.
        """
        if (s is None) == (fraction is None):
            raise ValueError("Specify exactly one of s or fraction")
        binding = FrameBinding.FRACTION if s is None else FrameBinding.ABSCISSA
        y, z = _as_vector(offset_yz, 2, "offset_yz")
        return Frame(
            self,
            binding,
            coordinate=fraction if s is None else s,
            local_transform=Transform(xyz=(0.0, y, z)),
        )

    def strain_coordinate(
        self, *, component: str, mode: int = 0, cell: int = 0
    ) -> Coordinate:
        """Select one strain coefficient for a transmission, constraint or passive load.

        Args:
            component: Strain component, for example "kappa_z".
            mode: Zero-based mode within this component.
            cell: Zero-based strain cell along this link.

        Returns:
            A selector resolved against the link's basis at model build.

        Raises:
            ValueError: If the link lacks a backbone or a selector is invalid.
        """
        return Coordinate(self, component=component, mode=mode, cell=cell)


@dataclass(frozen=True, slots=True)
class Coordinate:
    """Select a scalar joint motion or one coefficient of a rod's strain increment.

    Use JointSpec.coordinate or LinkSpec.strain_coordinate. Model construction
    checks that the cell and mode exist in the chosen spatial discretization.

    Args:
        owner: Physical joint or rod link.
        motion: Scalar member of a compound joint, otherwise None.
        component: Strain component name for a rod.
        mode: Zero-based mode within the component.
        cell: Zero-based strain cell along the link.

    Raises:
        ValueError: If the owner and selector are incompatible.
    """

    owner: JointSpec | LinkSpec
    """Joint or link that owns this coordinate."""
    _: KW_ONLY
    motion: JointSpec | None = None
    """Selected scalar member of a compound joint."""
    component: str | None = None
    """Canonical strain component name."""
    mode: int = 0
    """Index within the component's basis."""
    cell: int = 0
    """Index of the strain cell."""

    def __post_init__(self) -> None:
        """Check the selector before resolving the spatial discretization."""
        object.__setattr__(self, "mode", _integer(self.mode, "mode", minimum=0))
        object.__setattr__(self, "cell", _integer(self.cell, "cell", minimum=0))
        if isinstance(self.owner, JointSpec):
            if self.component is not None or self.mode or self.cell:
                raise ValueError("A joint coordinate cannot select strain")
            if self.owner.kind == "compound":
                if self.motion not in self.owner.motions:
                    raise ValueError("Select one scalar motion of this compound joint")
            elif self.owner.kind not in _SCALAR or self.motion is not None:
                raise ValueError("Expected a scalar joint without a motion selector")
        else:
            if not isinstance(self.owner, LinkSpec) or self.owner.length is None:
                raise ValueError("A strain coordinate requires a rod link")
            if self.motion is not None:
                raise ValueError("A strain coordinate cannot select a joint motion")
            if not isinstance(self.component, str) or self.component not in _COMPONENTS:
                raise ValueError(f"Unknown strain component {self.component!r}")


_SCALAR = ("revolute", "prismatic", "screw")


@dataclass(frozen=True, slots=True, eq=False)
class JointSpec(_FrameOwner):
    """Describe a joint or an ordered product of scalar motions.

    A mount maps the joint frame into its endpoint. The child pose in the
    parent endpoint frame is ``parent_xform @ motion @ child_xform.inverse()``.
    A compound motion uses the same pivot on both sides of each inner motion.

    Args:
        name: Joint name for diagnostics.
        kind: Joint family. Prefer the corresponding named factory.
        parent_xform: Parent anchor in the chosen parent frame.
        child_xform: Child anchor in the child's base frame.
        motions: Ordered scalar joints for a compound joint.
        axis: Unit vector in the parent anchor frame for a scalar motion.
        pitch: Screw translation per radian [m/rad].
        limits: Increasing lower and upper positions [rad or m], or unbounded.
        rest: Equilibrium position of the spring [rad or m].
        stiffness: Spring constant [N·m/rad or N/m].
        damping: Viscous damping coefficient [N·m·s/rad or N·s/m].
        armature: Additional inertia in the motion coordinate [kg·m² or kg].
        initial_position: Starting position [rad or m].
        initial_velocity: Starting velocity [rad/s or m/s].

    Raises:
        TypeError: If either mount is not a transform.
        ValueError: If a motion is invalid for this kind, the axis is not a unit
            vector, the limits are unordered or the physical parameters are invalid.
    """

    _frame_bindings: ClassVar[tuple[FrameBinding, ...]] = (
        FrameBinding.PARENT_ANCHOR,
        FrameBinding.CHILD_ANCHOR,
    )

    name: str
    """Joint or motion name."""
    kind: Literal[
        "fixed", "revolute", "prismatic", "screw", "compound", "planar", "free"
    ]
    """Kinematic family of the connection."""
    _: KW_ONLY
    parent_xform: Transform = Transform()
    """Pose of the parent anchor relative to the parent endpoint."""
    child_xform: Transform = Transform()
    """Pose of the child anchor relative to the child base."""
    motions: tuple[JointSpec, ...] = ()
    """Scalar motions in multiplication order, empty for a simple joint."""
    axis: Vector3 | None = None
    """Motion axis in parent anchor coordinates, shape (3,)."""
    pitch: float | None = None
    """Signed screw translation [m/rad]."""
    limits: tuple[float, float] | None = None
    """Position bounds ordered lower then upper [rad or m]."""
    rest: float = 0.0
    """Unloaded spring position [rad or m]."""
    stiffness: float = 0.0
    """Joint stiffness [N·m/rad or N/m]."""
    damping: float = 0.0
    """Joint damping [N·m·s/rad or N·s/m]."""
    armature: float = 0.0
    """Inertia reflected into the scalar joint [kg·m² or kg]."""
    initial_position: float = 0.0
    """Initial joint position [rad or m]."""
    initial_velocity: float = 0.0
    """Initial joint velocity [rad/s or m/s]."""

    def __post_init__(self) -> None:
        """Validate the ordered motion, mounts and scalar joint parameters."""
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
            "stiffness",
            "damping",
            "armature",
            "initial_position",
            "initial_velocity",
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

        axis = _as_vector(self.axis, 3, "axis")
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
            lower, upper = _as_vector(self.limits, 2, "limits")
            if lower >= upper:
                raise ValueError("Limits must be increasing")
            object.__setattr__(self, "limits", (lower, upper))

    def coordinate(self, *, motion: JointSpec | None = None) -> Coordinate:
        """Select one internal joint coordinate.

        Args:
            motion: Member of a compound joint. Omit for a scalar joint.

        Returns:
            A coordinate in radians or metres, according to the motion.

        Raises:
            ValueError: If the selection does not identify one scalar motion.
        """
        return Coordinate(self, motion=motion)

    @classmethod
    def fixed(
        cls,
        name: str = "fixed",
        *,
        parent_xform: Transform = Transform(),
        child_xform: Transform = Transform(),
    ) -> JointSpec:
        """Weld the two anchor frames.

        Args:
            name: Joint name for diagnostics.
            parent_xform: Pose of the parent anchor in the parent frame.
            child_xform: Pose of the child anchor in the child base frame.

        Returns:
            A joint with zero motion coordinates.

        Raises:
            TypeError: If either mount is not a transform.
        """
        return cls(
            name,
            "fixed",
            parent_xform=parent_xform,
            child_xform=child_xform,
        )

    @classmethod
    def revolute(
        cls,
        name: str,
        *,
        parent_xform: Transform = Transform(),
        child_xform: Transform = Transform(),
        axis: Vector3,
        limits: tuple[float, float] | None = None,
        rest: float = 0.0,
        stiffness: float = 0.0,
        damping: float = 0.0,
        armature: float = 0.0,
        initial_position: float = 0.0,
        initial_velocity: float = 0.0,
    ) -> JointSpec:
        """Allow rotation about a single axis.

        Args:
            name: Joint name for diagnostics.
            parent_xform: Pose of the parent anchor in the parent frame.
            child_xform: Pose of the child anchor in the child base frame.
            axis: Unit motion axis in the parent anchor frame.
            limits: Lower and upper positions [rad]. Omit for unbounded motion.
            rest: Unloaded spring position [rad].
            stiffness: Nonnegative spring constant [N·m/rad].
            damping: Nonnegative viscous coefficient [N·m·s/rad].
            armature: Nonnegative reflected inertia [kg·m²].
            initial_position: Initial position [rad].
            initial_velocity: Initial velocity [rad/s].

        Returns:
            A joint with one angular coordinate [rad].

        Raises:
            TypeError: If either mount is not a transform.
            ValueError: If the axis, limits or physical parameters are invalid.
        """
        return cls(
            name,
            "revolute",
            parent_xform=parent_xform,
            child_xform=child_xform,
            axis=axis,
            limits=limits,
            rest=rest,
            stiffness=stiffness,
            damping=damping,
            armature=armature,
            initial_position=initial_position,
            initial_velocity=initial_velocity,
        )

    @classmethod
    def prismatic(
        cls,
        name: str,
        *,
        parent_xform: Transform = Transform(),
        child_xform: Transform = Transform(),
        axis: Vector3,
        limits: tuple[float, float] | None = None,
        rest: float = 0.0,
        stiffness: float = 0.0,
        damping: float = 0.0,
        armature: float = 0.0,
        initial_position: float = 0.0,
        initial_velocity: float = 0.0,
    ) -> JointSpec:
        """Allow translation along a single axis.

        Args:
            name: Joint name for diagnostics.
            parent_xform: Pose of the parent anchor in the parent frame.
            child_xform: Pose of the child anchor in the child base frame.
            axis: Unit motion axis in the parent anchor frame.
            limits: Lower and upper positions [m]. Omit for unbounded motion.
            rest: Unloaded spring position [m].
            stiffness: Nonnegative spring constant [N/m].
            damping: Nonnegative viscous coefficient [N·s/m].
            armature: Nonnegative reflected inertia [kg].
            initial_position: Initial position [m].
            initial_velocity: Initial velocity [m/s].

        Returns:
            A joint with one linear coordinate [m].

        Raises:
            TypeError: If either mount is not a transform.
            ValueError: If the axis, limits or physical parameters are invalid.
        """
        return cls(
            name,
            "prismatic",
            parent_xform=parent_xform,
            child_xform=child_xform,
            axis=axis,
            limits=limits,
            rest=rest,
            stiffness=stiffness,
            damping=damping,
            armature=armature,
            initial_position=initial_position,
            initial_velocity=initial_velocity,
        )

    @classmethod
    def screw(
        cls,
        name: str,
        *,
        parent_xform: Transform = Transform(),
        child_xform: Transform = Transform(),
        axis: Vector3,
        pitch: float,
        limits: tuple[float, float] | None = None,
        rest: float = 0.0,
        stiffness: float = 0.0,
        damping: float = 0.0,
        armature: float = 0.0,
        initial_position: float = 0.0,
        initial_velocity: float = 0.0,
    ) -> JointSpec:
        """Couple translation and rotation along the same axis.

        Args:
            name: Joint name for diagnostics.
            parent_xform: Pose of the parent anchor in the parent frame.
            child_xform: Pose of the child anchor in the child base frame.
            axis: Unit motion axis in the parent anchor frame.
            pitch: Signed displacement along the axis per angle [m/rad].
            limits: Lower and upper positions [rad]. Omit for unbounded motion.
            rest: Unloaded spring position [rad].
            stiffness: Nonnegative spring constant [N·m/rad].
            damping: Nonnegative viscous coefficient [N·m·s/rad].
            armature: Nonnegative reflected inertia [kg·m²].
            initial_position: Initial position [rad].
            initial_velocity: Initial velocity [rad/s].

        Returns:
            A joint with one angle [rad] and translation equal to pitch times angle.

        Raises:
            TypeError: If either mount is not a transform.
            ValueError: If the axis, limits or physical parameters are invalid.
        """
        return cls(
            name,
            "screw",
            parent_xform=parent_xform,
            child_xform=child_xform,
            axis=axis,
            pitch=pitch,
            limits=limits,
            rest=rest,
            stiffness=stiffness,
            damping=damping,
            armature=armature,
            initial_position=initial_position,
            initial_velocity=initial_velocity,
        )

    @classmethod
    def compound(
        cls,
        name: str,
        *,
        parent_xform: Transform = Transform(),
        child_xform: Transform = Transform(),
        motions: Sequence[JointSpec],
    ) -> JointSpec:
        """Compose scalar motions in the supplied order.

        Args:
            name: Joint name for diagnostics.
            parent_xform: Pose of the parent anchor in the parent frame.
            child_xform: Pose of the child anchor in the child base frame.
            motions: At least two distinct scalar joints, applied in order.
                Each motion must have matching parent and child pivot poses.

        Returns:
            One joint with outer anchors and one coordinate per inner motion.

        Raises:
            TypeError: If either mount is not a transform.
            ValueError: If any motion repeats, is not scalar or has unequal
                pivot poses, or if fewer than two motions are supplied.
        """
        return cls(
            name,
            "compound",
            parent_xform=parent_xform,
            child_xform=child_xform,
            motions=tuple(motions),
        )

    @classmethod
    def planar(
        cls,
        name: str = "planar",
        *,
        parent_xform: Transform = Transform(),
        child_xform: Transform = Transform(),
    ) -> JointSpec:
        """Mount the root in the xy plane of the parent anchor.

        Args:
            name: Joint name for diagnostics.
            parent_xform: Pose of the parent anchor in the parent frame.
            child_xform: Pose of the child anchor in the child base frame.

        Returns:
            A root joint with rotation about z [rad], then x and y positions [m].

        Raises:
            TypeError: If either mount is not a transform.
        """
        return cls(
            name,
            "planar",
            parent_xform=parent_xform,
            child_xform=child_xform,
        )

    @classmethod
    def free(
        cls,
        name: str = "free",
        *,
        parent_xform: Transform = Transform(),
        child_xform: Transform = Transform(),
    ) -> JointSpec:
        """Give the root full spatial motion.

        Args:
            name: Joint name for diagnostics.
            parent_xform: Pose of the parent anchor in the parent frame.
            child_xform: Pose of the child anchor in the child base frame.

        Returns:
            A floating base with three rotational and three translational
            velocities.

        Raises:
            TypeError: If either mount is not a transform.
        """
        return cls(
            name,
            "free",
            parent_xform=parent_xform,
            child_xform=child_xform,
        )

    @property
    def parent_anchor(self) -> Frame:
        """Locate the joint frame before the relative motion.

        Returns:
            A frame following the parent endpoint and its mount transform.
        """
        return Frame(self, FrameBinding.PARENT_ANCHOR)

    @property
    def child_anchor(self) -> Frame:
        """Locate the joint frame after the relative motion.

        Returns:
            A frame following the child endpoint and its mount transform.
        """
        return Frame(self, FrameBinding.CHILD_ANCHOR)
