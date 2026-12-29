"""Mechanical transmissions and their routing choices."""

from . import routing
from .joint import JointTransmission
from .threadlike import Chamber, Pushrod, Tendon, ThreadlikeTransmission

Transmission = JointTransmission | Tendon | Pushrod | Chamber

__all__ = [
    "Chamber",
    "JointTransmission",
    "Pushrod",
    "Tendon",
    "ThreadlikeTransmission",
    "Transmission",
    "routing",
]
