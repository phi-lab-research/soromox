"""Resolve requested viewer geometry before any numerical execution."""

from dataclasses import dataclass

from ..execution import ModelRuntime, UnsupportedQueryError
from ..execution.queries import Query

_REQUIREMENTS = {
    "centerline": ("forward_kinematics",),
    "joint_frames": ("forward_kinematics",),
    "surface": ("forward_kinematics", "cross_section_contours"),
    "routes": ("route_geometry",),
    "actuators": ("actuator_efforts",),
}


@dataclass(frozen=True)
class GeometryRequest:
    """Select the visual layers needed by a viewer.

    Args:
        layers: Ordered layer names.
    """

    layers: tuple[str, ...] = ("centerline",)

    def bind(self, runtime: ModelRuntime) -> dict[str, Query]:
        """Resolve dependencies once when binding a viewer.

        Args:
            runtime: Owner of all geometry operands.

        Returns:
            Required queries indexed by operation.

        Raises:
            UnsupportedQueryError: If any layer is unavailable.
            ValueError: If a layer name is unknown.
        """
        queries = {}
        for layer in self.layers:
            if layer not in _REQUIREMENTS:
                raise ValueError(f"Unknown layer {layer}")
            for name in _REQUIREMENTS[layer]:
                if name in queries:
                    continue
                try:
                    queries[name] = runtime.query(name)
                except UnsupportedQueryError as error:
                    raise UnsupportedQueryError(f"Layer {layer}: {error}") from error
        return queries
