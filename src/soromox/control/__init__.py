"""Public control API."""

from typing import TYPE_CHECKING

from soromox._lazy import lazy_exports

# ruff: noqa: F401
if TYPE_CHECKING:
    from .actuation_space import (
        ActuationSpaceBaseController,
    )
    from .actuation_space import (
        FeedforwardCompensationTracker as ActuationSpaceFeedforwardCompensationTracker,
    )
    from .actuation_space import (
        GravityCancellationRegulator as ActuationSpaceGravityCancellationRegulator,
    )
    from .actuation_space import (
        MixedStateFeedbackTracker as ActuationSpaceMixedStateFeedbackTracker,
    )
    from .actuation_space import (
        PIDController as ActuationSpacePIDController,
    )
    from .actuation_space import (
        PotentialCancellationRegulator as ActuationSpacePotentialCancellationRegulator,
    )
    from .actuation_space import (
        PotentialCompensationRegulator as ActuationSpacePotentialCompensationRegulator,
    )
    from .base_controller import BaseController
    from .closed_form_model_based_controller import ClosedFormModelBasedController
    from .configuration_space import (
        ComputedTorqueTracker as ConfigurationSpaceComputedTorqueTracker,
    )
    from .configuration_space import (
        FeedforwardCompensationTracker as ConfigurationSpaceFeedforwardCompensationTracker,
    )
    from .configuration_space import (
        GravityCancellationRegulator as ConfigurationSpaceGravityCancellationRegulator,
    )
    from .configuration_space import (
        MixedStateFeedbackTracker as ConfigurationSpaceMixedStateFeedbackTracker,
    )
    from .configuration_space import (
        PIDController as ConfigurationSpacePIDController,
    )
    from .configuration_space import (
        PotentialCancellationRegulator as ConfigurationSpacePotentialCancellationRegulator,
    )
    from .configuration_space import (
        PotentialCompensationRegulator as ConfigurationSpacePotentialCompensationRegulator,
    )
    from .operational_space import (
        ImpedanceControlTracker as OperationalSpaceImpedanceControlTracker,
    )
    from .operational_space import OperationalSpaceBaseController
    from .operational_space import (
        SynergisticController as OperationalSpaceSynergisticController,
    )
    from .pid_control import PIDControl, PIDControllerState
    from .reference_trajectory import ReferenceTrajectory

__all__, __getattr__, __dir__ = lazy_exports(
    __name__,
    {
        ".actuation_space": [
            "ActuationSpaceBaseController",
            "ActuationSpaceFeedforwardCompensationTracker",
            "ActuationSpaceGravityCancellationRegulator",
            "ActuationSpaceMixedStateFeedbackTracker",
            "ActuationSpacePIDController",
            "ActuationSpacePotentialCancellationRegulator",
            "ActuationSpacePotentialCompensationRegulator",
        ],
        ".base_controller": ["BaseController"],
        ".closed_form_model_based_controller": ["ClosedFormModelBasedController"],
        ".configuration_space": [
            "ConfigurationSpaceComputedTorqueTracker",
            "ConfigurationSpaceFeedforwardCompensationTracker",
            "ConfigurationSpaceGravityCancellationRegulator",
            "ConfigurationSpaceMixedStateFeedbackTracker",
            "ConfigurationSpacePIDController",
            "ConfigurationSpacePotentialCancellationRegulator",
            "ConfigurationSpacePotentialCompensationRegulator",
        ],
        ".operational_space": [
            "OperationalSpaceImpedanceControlTracker",
            "OperationalSpaceBaseController",
            "OperationalSpaceSynergisticController",
        ],
        ".pid_control": ["PIDControl", "PIDControllerState"],
        ".reference_trajectory": ["ReferenceTrajectory"],
    },
    aliases={
        "ActuationSpaceFeedforwardCompensationTracker": "FeedforwardCompensationTracker",
        "ActuationSpaceGravityCancellationRegulator": "GravityCancellationRegulator",
        "ActuationSpaceMixedStateFeedbackTracker": "MixedStateFeedbackTracker",
        "ActuationSpacePIDController": "PIDController",
        "ActuationSpacePotentialCancellationRegulator": "PotentialCancellationRegulator",
        "ActuationSpacePotentialCompensationRegulator": "PotentialCompensationRegulator",
        "ConfigurationSpaceComputedTorqueTracker": "ComputedTorqueTracker",
        "ConfigurationSpaceFeedforwardCompensationTracker": "FeedforwardCompensationTracker",
        "ConfigurationSpaceGravityCancellationRegulator": "GravityCancellationRegulator",
        "ConfigurationSpaceMixedStateFeedbackTracker": "MixedStateFeedbackTracker",
        "ConfigurationSpacePIDController": "PIDController",
        "ConfigurationSpacePotentialCancellationRegulator": "PotentialCancellationRegulator",
        "ConfigurationSpacePotentialCompensationRegulator": "PotentialCompensationRegulator",
        "OperationalSpaceImpedanceControlTracker": "ImpedanceControlTracker",
        "OperationalSpaceSynergisticController": "SynergisticController",
    },
)
