"""Mechanical transmissions and their routing choices."""

from . import routing
from .affine import AffineTransmission
from .threadlike import Chamber, Pushrod, Tendon, ThreadlikeTransmission

Transmission = AffineTransmission | Tendon | Pushrod | Chamber

__all__ = [
    "Chamber",
    "AffineTransmission",
    "Pushrod",
    "Tendon",
    "ThreadlikeTransmission",
    "Transmission",
    "routing",
]
