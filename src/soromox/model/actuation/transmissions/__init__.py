"""Mechanical transmissions and their routing choices."""

from . import routing
from .fixed import FixedTransmission
from .joint import JointEffort
from .threadlike import Chamber, Pushrod, Tendon, ThreadlikeTransmission

Transmission = JointEffort | FixedTransmission | Tendon | Pushrod | Chamber

__all__ = [
    "Chamber",
    "FixedTransmission",
    "JointEffort",
    "Pushrod",
    "Tendon",
    "ThreadlikeTransmission",
    "Transmission",
    "routing",
]
