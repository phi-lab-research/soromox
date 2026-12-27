"""Backend independent mechanical results and attachment descriptions."""

from dataclasses import dataclass
from typing import Generic, TypeVar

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
