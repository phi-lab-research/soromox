"""Shared rendering configuration. Import each viewer from its own module."""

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

__all__ = [
    "CameraConfig",
    "RendererConfig",
    "SceneConfig",
    "GroundPlaneConfig",
    "BackdropConfig",
    "MaterialConfig",
    "AmbientLightConfig",
    "DirectionalLightConfig",
    "PointLightConfig",
    "GeometryConfig",
    "RenderOutputConfig",
    "ActuatorStyleConfig",
    "BackboneColorConfig",
    "RendererColorConfig",
    "ColorLegend",
    "list_builtin_palettes",
    "list_builtin_themes",
    "get_color_theme",
    "VideoEncodingConfig",
]
