"""Mechanical transmissions and their routing choices."""

from . import routing
from .coordinate import CoordinateTransmission
from .threadlike import Chamber, Pushrod, Tendon, ThreadlikeTransmission

Transmission = CoordinateTransmission | Tendon | Pushrod | Chamber

__all__ = [
    "Chamber",
    "CoordinateTransmission",
    "Pushrod",
    "Tendon",
    "ThreadlikeTransmission",
    "Transmission",
    "routing",
]
