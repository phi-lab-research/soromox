"""Model declarations for continuous and sampled actuator dynamics."""

from .custom import CustomActuatorModel
from .direct import DirectEffort
from .filtered import FilteredPressure, FilteredTension

ActuatorModel = DirectEffort | FilteredPressure | FilteredTension | CustomActuatorModel

__all__ = [
    "ActuatorModel",
    "CustomActuatorModel",
    "DirectEffort",
    "FilteredPressure",
    "FilteredTension",
]
