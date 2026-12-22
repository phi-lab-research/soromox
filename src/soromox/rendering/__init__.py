"""Public rendering API."""

from typing import TYPE_CHECKING

from soromox._lazy import lazy_exports

# ruff: noqa: F401
if TYPE_CHECKING:
    from soromox.rendering.actuation import actuator_visual_layers
    from soromox.rendering.actuators import (
        ActuatorVisualLayer,
        BatchedActuatorVisualLayer,
        TrajectoryActuatorVisualLayer,
    )
    from soromox.rendering.base import BaseSoftRobotRenderer
    from soromox.rendering.config import (
        AmbientLightConfig,
        BackdropConfig,
        DirectionalLightConfig,
        GeometryConfig,
        GroundPlaneConfig,
        MaterialConfig,
        PointLightConfig,
        RendererConfig,
        RenderOutputConfig,
        SceneConfig,
    )
    from soromox.rendering.config.camera import CameraConfig
    from soromox.rendering.config.colors import (
        ActuatorStyleConfig,
        BackboneColorConfig,
        ColorLegend,
        RendererColorConfig,
        get_color_theme,
        list_builtin_palettes,
        list_builtin_themes,
    )
    from soromox.rendering.config.output import VideoEncodingConfig
    from soromox.rendering.cross_sections import (
        CrossSection,
        CrossSectionSweepLayout,
        DiscreteCrossSectionMarker,
        cross_section_sweep_layout,
        evaluate_cross_sections,
        loft_cross_section_contours,
        loft_cross_sections,
        register_cross_section_contour,
        sweep_cross_sections,
    )
    from soromox.rendering.helicoidal import (
        HelicoidalModuleVisual,
        HelicoidalViserRenderer,
        HelicoidalVisualConfig,
    )
    from soromox.rendering.isupport import (
        ISupportViserRenderer,
        ISupportVisualConfig,
    )
    from soromox.rendering.matplotlib_renderer import MatplotlibRenderer
    from soromox.rendering.open3d_renderer import Open3DRenderer
    from soromox.rendering.opencv_planar_renderer import OpenCVPlanarRenderer
    from soromox.rendering.planar_hsa.opencv_renderer import OpenCVPlanarHSARenderer
    from soromox.rendering.umarm import UMArmViserRenderer
    from soromox.rendering.viser_renderer import ViserRenderer

__all__, _resolve, __dir__ = lazy_exports(
    __name__,
    {
        ".actuation": ["actuator_visual_layers"],
        ".actuators": [
            "ActuatorVisualLayer",
            "BatchedActuatorVisualLayer",
            "TrajectoryActuatorVisualLayer",
        ],
        ".base": ["BaseSoftRobotRenderer"],
        ".config": [
            "AmbientLightConfig",
            "BackdropConfig",
            "DirectionalLightConfig",
            "GeometryConfig",
            "GroundPlaneConfig",
            "MaterialConfig",
            "PointLightConfig",
            "RendererConfig",
            "RenderOutputConfig",
            "SceneConfig",
        ],
        ".config.camera": ["CameraConfig"],
        ".config.colors": [
            "ActuatorStyleConfig",
            "BackboneColorConfig",
            "ColorLegend",
            "RendererColorConfig",
            "get_color_theme",
            "list_builtin_palettes",
            "list_builtin_themes",
        ],
        ".config.output": ["VideoEncodingConfig"],
        ".cross_sections": [
            "CrossSection",
            "CrossSectionSweepLayout",
            "DiscreteCrossSectionMarker",
            "cross_section_sweep_layout",
            "evaluate_cross_sections",
            "loft_cross_section_contours",
            "loft_cross_sections",
            "register_cross_section_contour",
            "sweep_cross_sections",
        ],
        ".matplotlib_renderer": ["MatplotlibRenderer"],
        ".open3d_renderer": ["Open3DRenderer"],
        ".viser_renderer": ["ViserRenderer"],
        ".umarm": ["UMArmViserRenderer"],
        ".isupport": ["ISupportViserRenderer", "ISupportVisualConfig"],
        ".helicoidal": [
            "HelicoidalModuleVisual",
            "HelicoidalViserRenderer",
            "HelicoidalVisualConfig",
        ],
        ".opencv_planar_renderer": ["OpenCVPlanarRenderer"],
        ".planar_hsa.opencv_renderer": ["OpenCVPlanarHSARenderer"],
    },
)

# Existing examples test optional renderer availability with "is None".
_OPTIONAL = (
    "Open3DRenderer",
    "ViserRenderer",
    "UMArmViserRenderer",
    "ISupportViserRenderer",
    "ISupportVisualConfig",
    "HelicoidalModuleVisual",
    "HelicoidalViserRenderer",
    "HelicoidalVisualConfig",
    "OpenCVPlanarRenderer",
    "OpenCVPlanarHSARenderer",
)


def __getattr__(name: str):
    """Resolve only the requested renderer and its dependencies."""
    try:
        return _resolve(name)
    except ImportError:
        if name in _OPTIONAL:
            return None
        raise
