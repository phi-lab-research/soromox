__all__ = [
    "DEFAULT_GRAVITY_MAGNITUDE",
    "BaseSystemParams",
    "BaseSoftRobotParams",
    "BaseContinuumSoftRobotParams",
    "BaseArticulatedSoftRobotParams",
    "validate_planar_base_pose",
    "validate_quaternion_base_pose",
]

from typing import Any, ClassVar

import equinox as eqx
import numpy as np
from jax import Array
from jax import numpy as jnp

from soromox.execution.jax.parameters import BaseSystemParams, _as_eager_numpy
from soromox.execution.jax.parameters import _contains_tracer as _contains_tracer

DEFAULT_GRAVITY_MAGNITUDE = 9.81


def _validate_finite_array(
    name: str, value: Array, expected_shape: tuple[int, ...]
) -> Array:
    """Validate an eager array's shape and finite values.

    Args:
        name: Parameter name used in errors.
        value: Concrete input accepted by JAX.
        expected_shape: Required array shape.

    Returns:
        JAX array with the original normalization and placement semantics.
    """
    array = jnp.asarray(value)
    if array.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {array.shape}.")
    if not np.isfinite(_as_eager_numpy(array)).all():
        raise ValueError(f"{name} must contain only finite values.")
    return array


def validate_planar_base_pose(name: str, value: Array) -> None:
    """Validate a planar base pose.

    Args:
        name: Parameter name used in error messages.
        value: Planar pose array with shape ``(3,)`` in ``[theta, x, y]``
            order. ``theta`` is a right-handed rotation angle in radians about
            the out-of-plane z-axis. ``x`` and ``y`` are direct translation
            coordinates in the parent frame.

    Returns:
        None.

    Raises:
        ValueError: If the shape is not ``(3,)`` or any entry is non-finite.
    """
    _validate_finite_array(name, value, (3,))


def validate_quaternion_base_pose(
    name: str,
    value: Array,
    expected_shape: tuple[int, ...],
    *,
    min_norm: float = 1e-12,
) -> None:
    """Validate a scalar-last quaternion base pose.

    Args:
        name: Parameter name used in error messages.
        value: Base pose array whose first four entries are a scalar-last
            Hamilton quaternion in ``[qx, qy, qz, qw]`` order. Spatial systems
            use shape ``(7,)`` with ``[qx, qy, qz, qw, x, y, z]``.
        expected_shape: Required full pose shape, typically ``(7,)``.
        min_norm: Minimum allowed Euclidean norm for the quaternion component.

    Parameter objects are checked for finite entries and nonzero quaternion
    norm. Transform helpers still avoid zero-norm division to keep runtime code
    finite.

    Returns:
        ``None`` after successful validation.

    Raises:
        ValueError: If the shape is wrong, any entry is non-finite, or the
            quaternion component is zero or numerically too small to normalize
            safely.
    """
    pose = _validate_finite_array(name, value, expected_shape)
    quaternion_norm = float(jnp.linalg.norm(pose[:4]))
    if quaternion_norm <= min_norm:
        raise ValueError(
            f"{name} quaternion must have norm greater than {min_norm}, "
            f"got {quaternion_norm}."
        )


class BaseSoftRobotParams(BaseSystemParams):
    """Common dynamic parameters, with gravity expressed in the world frame."""

    is_planar: ClassVar[bool | None] = None

    gravity: Array | None = eqx.field(default=None, kw_only=True)

    def __check_init__(self) -> None:
        object.__setattr__(self, "gravity", self._resolve_gravity(self.gravity))

    @classmethod
    def _require_planarity(cls) -> bool:
        if cls.is_planar is None:
            raise TypeError(f"{cls.__name__} must declare is_planar as True or False.")
        return cls.is_planar

    @classmethod
    def _default_gravity(cls) -> Array:
        if cls._require_planarity():
            return jnp.asarray([0.0, -DEFAULT_GRAVITY_MAGNITUDE])
        return jnp.asarray([0.0, 0.0, -DEFAULT_GRAVITY_MAGNITUDE])

    @classmethod
    def _resolve_gravity(cls, gravity: Array | None) -> Array:
        if gravity is None:
            return cls._default_gravity()
        return jnp.asarray(gravity)

    def _normalize_replacement(self, name: str, value: Any) -> Any:
        if name == "gravity":
            return type(self)._resolve_gravity(value)
        return value


class BaseContinuumSoftRobotParams(BaseSoftRobotParams):
    """Shared dynamic parameters for continuum soft robots.

    Concrete continuum systems expose their batched physical values through a
    shared ``ContinuumLinkParams`` field named ``link``. The field is declared
    by concrete subclasses to keep this base module independent from the
    reusable component package.
    """


class BaseArticulatedSoftRobotParams(BaseSoftRobotParams):
    """Shared dynamic parameters for articulated systems.

    The leading axis indexes joints/links. Stiffness, damping, and reference
    coordinates are dynamic arrays so optimization can update them without
    changing the system structure. ``joint_rest_configuration`` is the joint
    coordinate at which the elastic joint force is zero.
    """

    mass: Array
    joint_stiffness: Array
    joint_damping: Array
    joint_rest_configuration: Array
