"""Backend-independent models with resolved spatial coordinates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .layout import JointLayout, LinkLayout, resolve_layout
from .spatial_discretization import GVS
from .specs import LinkSpec

if TYPE_CHECKING:
    from .graph import ModelSpec


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Model:
    """Represent a physical mechanism with a fixed spatial discretization.

    Build with ModelSpec.build. Each build has a distinct identity,
    including builds sharing the same immutable graph or quadrature grids.
    """

    spec: ModelSpec
    """Original physical graph, including closures and attached masses."""
    link_layouts: tuple[LinkLayout, ...]
    """Link coordinates and grids in depth-first order, root first."""
    joint_layouts: tuple[JointLayout, ...]
    """Incoming joint coordinates in the same order as their child links."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        spatial_discretization: GVS | Mapping[LinkSpec, GVS] | None = None,
    ) -> None:
        """Resolve the model on the host.

        Args:
            spec: Validated physical mechanism.
            spatial_discretization: Shared GVS or one choice per rod. Omit
                for a mechanism consisting entirely of prescribed bodies.

        Raises:
            TypeError: If a spatial discretization has the wrong type.
            ValueError: If targets, strain support or integration rules are invalid.
        """
        object.__setattr__(self, "spec", spec)
        links, joints = resolve_layout(spec, spatial_discretization)
        object.__setattr__(self, "link_layouts", links)
        object.__setattr__(self, "joint_layouts", joints)

    @property
    def num_generalized_coordinates(self) -> int:
        """Count configuration entries per world.

        Returns:
            Width of q, including four quaternion entries for a free root.
        """
        return self.link_layouts[-1].q.stop

    @property
    def num_generalized_velocities(self) -> int:
        """Count independent velocity entries before applying loop constraints.

        Returns:
            Width of v, including three angular velocities for a free root.
        """
        return self.link_layouts[-1].v.stop

    @property
    def num_control_inputs(self) -> int:
        """Count command entries per world.

        Returns:
            Combined input width in actuator declaration order.
        """
        return sum(drive.num_control_inputs for drive in self.spec.actuators)

    @property
    def num_actuator_states(self) -> int:
        """Count physical memory entries per world.

        Returns:
            Continuous and discrete actuator state width, counting shared fields once.
        """
        return sum(drive.num_actuator_states for drive in self.spec.actuators)

    @property
    def num_efforts(self) -> int:
        """Count transmitted efforts per world.

        Returns:
            Number of scalar drive outputs before projection to generalized loads.
        """
        return sum(drive.num_efforts for drive in self.spec.actuators)
