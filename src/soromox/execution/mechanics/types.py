"""Backend independent mechanical results and attachment descriptions."""

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from ... import model as sm

_Array = TypeVar("_Array")


@dataclass(frozen=True, slots=True)
class DynamicsTerms(Generic[_Array]):
    """Group the four terms in the unconstrained manipulator equation.

    Each array has the runtime precision and device. The world axis W is
    local to one model. All forces are efforts conjugate to the nv velocity
    components, with the signs in ``M @ a + Cv + G + P = tau``. Warp can
    fill caller-owned arrays without replacing the container.

    Args:
        inertia_matrix: Generalized inertia M of shape ``(W, nv, nv)``.
        coriolis_force: Coriolis and centrifugal effort Cv of shape ``(W, nv)``.
        gravity_force: Gravity compensation G of shape ``(W, nv)``.
        passive_force: Elastic and damping compensation P of shape ``(W, nv)``.
    """

    inertia_matrix: _Array
    """Map generalized accelerations to inertial effort."""
    coriolis_force: _Array
    """Velocity dependent effort excluding damping and gravity."""
    gravity_force: _Array
    """Effort required to balance gravity."""
    passive_force: _Array
    """Effort required to balance passive elements."""


@dataclass(frozen=True)
class Site:
    """A rigid offset from a body, joint anchor or rod section.

    Args:
        joint_depth: Active joint count or one for a moving rod section.
        fraction: Scale the coordinate by current rod length.
        coordinate: Scalar, vector or sample grid.
        transform: Offset from the moving frame.
    """

    joint_depth: int
    """Number of moving ancestors, including this body."""
    fraction: bool
    """Whether the coordinate scales with the reference length."""
    coordinate: Any
    """Material abscissa in meters or a dimensionless fraction."""
    transform: sm.Transform
    """Rigid transform from the attachment frame to its moving reference."""
