"""Host descriptions of rigid transforms and material frame attachments."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, replace
from enum import Enum, auto
from math import cos, sin
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from .specs import JointSpec, LinkSpec

Vector3 = tuple[float, float, float]
Matrix3 = tuple[Vector3, Vector3, Vector3]
Coordinate = float | tuple[float, ...] | tuple[tuple[float, ...], ...]


def _as_vector(value: ArrayLike, size: int, name: str) -> tuple[float, ...]:
    """Copy a host vector into immutable storage.

    Args:
        value: Input components in their declared order.
        size: Required number of components.
        name: Field name to include in validation errors.

    Returns:
        A tuple of finite components.

    Raises:
        ValueError: If the vector has the wrong shape or a nonfinite entry.
    """
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} requires {size} finite components")
    return tuple(array.tolist())


@dataclass(frozen=True, slots=True, init=False)
class Transform:
    """Map points from a local frame into its parent frame."""

    xyz: Vector3
    """Local origin in parent coordinates [m], shape (3,)."""
    rotation: Matrix3
    """Local basis vectors in parent coordinates, stored as columns."""

    def __init__(
        self,
        xyz: ArrayLike = (0.0, 0.0, 0.0),
        *,
        rpy: ArrayLike | None = None,
        rotation: ArrayLike | None = None,
    ) -> None:
        """Construct a pose from a translation and one orientation representation.

        Args:
            xyz: Translation along the parent axes [m], shape (3,).
            rpy: Roll, pitch and yaw [rad]. Apply Rz(yaw) Ry(pitch) Rx(roll).
            rotation: Proper rotation matrix, shape (3, 3). The orientation
                defaults to identity when both orientation arguments are absent.

        Raises:
            ValueError: If both orientations are supplied, the matrix is not a
                proper rotation, or an input has invalid shape or values.
        """
        if rotation is None:
            roll, pitch, yaw = _as_vector(
                (0.0, 0.0, 0.0) if rpy is None else rpy, 3, "rpy"
            )
            cr, cp, cy = cos(roll), cos(pitch), cos(yaw)
            sr, sp, sy = sin(roll), sin(pitch), sin(yaw)
            rotation = (
                (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
                (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
                (-sp, cp * sr, cp * cr),
            )
        else:
            if rpy is not None:
                raise ValueError("Specify only one of rpy or rotation")
            rot = np.asarray(rotation, dtype=float)
            if (
                rot.shape != (3, 3)
                or not np.isfinite(rot).all()
                or not np.allclose(rot.T @ rot, np.eye(3), rtol=0, atol=1e-9)
                or np.linalg.det(rot) < 0
            ):
                raise ValueError("Expected a proper 3 x 3 rotation")
            rotation = tuple(map(tuple, rot.tolist()))
        object.__setattr__(self, "xyz", _as_vector(xyz, 3, "xyz"))
        object.__setattr__(self, "rotation", rotation)

    @property
    def matrix(self) -> np.ndarray:
        """Express the pose as a homogeneous transform.

        Returns:
            A new array of shape (4, 4) with translation [m] in the last column.
        """
        result = np.eye(4)
        result[:3, :3] = self.rotation
        result[:3, 3] = self.xyz
        return result

    def __matmul__(self, other: Transform) -> Transform:
        """Compose two successive frame transforms.

        Args:
            other: Transform from the child into this local frame.

        Returns:
            The child pose in the parent frame, following X_AB @ X_BC = X_AC.
        """
        pose = self.matrix @ other.matrix
        return Transform(pose[:3, 3], rotation=pose[:3, :3])

    def inverse(self) -> Transform:
        """Reverse the direction of the transform.

        Returns:
            The parent pose expressed in this local frame.
        """
        rotation = np.asarray(self.rotation).T
        return Transform(-rotation @ self.xyz, rotation=rotation)


class FrameBinding(Enum):
    """Rule for locating a frame on its owner.

    Attributes:
        WORLD: Fixed origin of the world.
        BASE: Link entrance or body origin.
        TIP: Link exit or prescribed body tip.
        ABSCISSA: Distance along the reference backbone [m].
        FRACTION: Fraction of the reference length.
        PARENT_ANCHOR: Joint mount fixed to the parent endpoint.
        CHILD_ANCHOR: Joint mount fixed to the child endpoint.
        CHORD: Interpolated point on an indexed simulation chord.
    """

    WORLD = auto()
    BASE = auto()
    TIP = auto()
    ABSCISSA = auto()
    FRACTION = auto()
    PARENT_ANCHOR = auto()
    CHILD_ANCHOR = auto()
    CHORD = auto()


class _FrameOwner:
    """Bindings supported by each physical entity, independent of graph membership."""

    __slots__ = ()
    _frame_bindings: tuple[FrameBinding, ...]


@dataclass(frozen=True, slots=True)
class Frame:
    """Identify a frame on a link, joint or the world.

    Use a scalar for a shared point, (W,) for one point per world, or (W, S)
    for query samples. A row of shape (1, S) broadcasts across worlds.
    Attachments require a scalar or (W,), even when S is one.

    Args:
        owner: A link, a joint, or None for the world.
        binding: Rule used to resolve the frame.
        coordinate: Material distance [m], fraction or chord interpolation
            parameter. Only material and chord bindings take a coordinate.
        chord_index: Zero-based index for a chord binding.
        local_transform: Pose relative to the resolved frame.
        label: Optional name carried by an imported asset.

    Raises:
        TypeError: If the binding or local transform has the wrong type.
        ValueError: If the binding, owner, index or coordinates are inconsistent.
    """

    owner: LinkSpec | JointSpec | None
    """Physical object defining the frame, or None for the world."""
    binding: FrameBinding
    """Location rule on the owner."""
    _: KW_ONLY
    coordinate: Coordinate | None = None
    """Reference abscissa [m] or unitless fraction in [0, 1], in world order."""
    chord_index: int | None = None
    """Simulation chord index for an imported chord frame."""
    local_transform: Transform = Transform()
    """Additional pose in the resolved frame's axes."""
    label: str | None = None
    """Optional asset name, independent of the owner's identity."""

    def __post_init__(self) -> None:
        """Validate the binding and copy coordinates into immutable storage."""
        if not isinstance(self.local_transform, Transform):
            raise TypeError("local_transform must be a Transform")
        if not isinstance(self.binding, FrameBinding):
            raise TypeError("Expected a FrameBinding")
        if self.binding is FrameBinding.WORLD:
            if self.owner is not None:
                raise ValueError("A world frame has no owner")
        elif (
            not isinstance(self.owner, _FrameOwner)
            or self.binding not in self.owner._frame_bindings
        ):
            raise ValueError(f"Invalid owner for {self.binding.name}")

        if self.binding is FrameBinding.CHORD:
            if type(self.chord_index) is not int or self.chord_index < 0:
                raise ValueError("A chord needs a nonnegative integer chord_index")
        elif self.chord_index is not None:
            raise ValueError("Only a chord accepts chord_index")

        if self.binding not in (
            FrameBinding.ABSCISSA,
            FrameBinding.FRACTION,
            FrameBinding.CHORD,
        ):
            if self.coordinate is not None:
                raise ValueError(f"{self.binding.name} takes no coordinate")
            return
        if self.owner.length is None:
            raise ValueError("Material coordinates require a rod link")
        upper = self.owner.length if self.binding is FrameBinding.ABSCISSA else 1.0
        values = np.asarray(self.coordinate, dtype=float)
        if (
            values.ndim > 2
            or not values.size
            or not np.all((values >= 0) & (values <= upper))
        ):
            raise ValueError(
                f"Expected coordinates in [0, {upper}] with shape (), (W,) or (W,S)"
            )
        if values.ndim == 2:
            coordinate = tuple(map(tuple, values.tolist()))
        elif values.ndim == 1:
            coordinate = tuple(values.tolist())
        else:
            coordinate = float(values)
        object.__setattr__(self, "coordinate", coordinate)

    def offset(self, transform: Transform) -> Frame:
        """Append a rigid offset in this frame's local axes.

        Args:
            transform: Pose of the new frame relative to this one.

        Returns:
            A frame with the same binding and local pose
            ``self.local_transform @ transform``.
        """
        return replace(self, local_transform=self.local_transform @ transform)

    def _validate_attachment(self) -> None:
        """Require a single attachment point per world.

        Raises:
            ValueError: If the coordinate includes a sample axis.
        """
        if isinstance(self.coordinate, tuple) and isinstance(self.coordinate[0], tuple):
            raise ValueError(
                "An attachment needs one coordinate per world, without a sample axis"
            )


world_frame = Frame(None, FrameBinding.WORLD)
"""Fixed world origin for references and closure constraints."""
