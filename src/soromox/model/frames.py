"""Host descriptions of rigid transforms and material frame attachments."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, auto
from math import cos, sin
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .specs import JointSpec, LinkSpec

Vector3 = tuple[float, float, float]
Matrix3 = tuple[Vector3, Vector3, Vector3]
Coordinate = float | tuple[float, ...] | tuple[tuple[float, ...], ...]


def _vector(value, size: int, name: str) -> tuple[float, ...]:
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} requires {size} finite components")
    return tuple(array.tolist())


@dataclass(frozen=True, slots=True, init=False)
class Transform:
    """Rigid pose in meters with Rz(yaw) Ry(pitch) Rx(roll) angles in radians."""

    xyz: Vector3
    rotation: Matrix3

    def __init__(self, xyz=(0.0, 0.0, 0.0), rpy=None, *, rotation=None):
        if rotation is None:
            roll, pitch, yaw = _vector(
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
        object.__setattr__(self, "xyz", _vector(xyz, 3, "xyz"))
        object.__setattr__(self, "rotation", rotation)

    @property
    def matrix(self) -> np.ndarray:
        """Return a separate homogeneous matrix mapping local to parent coordinates."""
        result = np.eye(4)
        result[:3, :3] = self.rotation
        result[:3, 3] = self.xyz
        return result

    def __matmul__(self, other: Transform) -> Transform:
        pose = self.matrix @ other.matrix
        return Transform(pose[:3, 3], rotation=pose[:3, :3])

    def inverse(self) -> Transform:
        rotation = np.asarray(self.rotation).T
        return Transform(-rotation @ self.xyz, rotation=rotation)


class FrameBinding(Enum):
    """Rule for locating a frame on its owner."""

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
    _bindings: tuple[FrameBinding, ...]


@dataclass(frozen=True, slots=True)
class Frame:
    """A material or rigid frame, with an optional local pose.

    A scalar coordinate is shared. A vector selects one point per world.
    A matrix selects multiple samples per world and is valid only for queries.
    """

    owner: LinkSpec | JointSpec | None
    binding: FrameBinding
    coordinate: Coordinate | None = None
    chord_index: int | None = None
    local_transform: Transform = Transform()
    label: str | None = None

    def __post_init__(self):
        if not isinstance(self.local_transform, Transform):
            raise TypeError("local_transform must be a Transform")
        if not isinstance(self.binding, FrameBinding):
            raise TypeError("Expected a FrameBinding")
        if self.binding is FrameBinding.WORLD:
            if self.owner is not None:
                raise ValueError("A world frame has no owner")
        elif (
            not isinstance(self.owner, _FrameOwner)
            or self.binding not in self.owner._bindings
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
        """Append a pose in this frame's local axes."""
        return replace(self, local_transform=self.local_transform @ transform)

    def _validate_attachment(self):
        if isinstance(self.coordinate, tuple) and isinstance(self.coordinate[0], tuple):
            raise ValueError(
                "An attachment needs one coordinate per world, without a sample axis"
            )


world_frame = Frame(None, FrameBinding.WORLD)
