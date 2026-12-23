"""Model declarations for continuous and sampled actuator dynamics."""

from .custom import CustomActuatorModel
from .direct import DirectEffort

ActuatorModel = DirectEffort | CustomActuatorModel

__all__ = [
    "ActuatorModel",
    "CustomActuatorModel",
    "DirectEffort",
]
