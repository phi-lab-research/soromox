"""Mechanical transmissions and their routing choices."""

from . import routing
from .fixed_ratio import FixedRatioTransmission
from .threadlike import Chamber, Pushrod, Tendon, ThreadlikeTransmission

Transmission = FixedRatioTransmission | Tendon | Pushrod | Chamber

__all__ = [
    "Chamber",
    "FixedRatioTransmission",
    "Pushrod",
    "Tendon",
    "ThreadlikeTransmission",
    "Transmission",
    "routing",
]
