# Actuators and passive loads

An actuator model describes how a command produces force, torque or pressure
over time. Choose a [transmission](transmissions.md) for each output.
The [modeling guide](../../user-guide/modeling/actuation.md) compares a direct
drive with filtered tension and pressure commands.

::: soromox.model.ActuatorSpec

## Actuator models and dynamics

::: soromox.model.DirectEffort

## Command filters

::: soromox.model.FirstOrderFilter

## Custom actuator models

::: soromox.model.CustomActuatorModel

Use the [parameter and state fields](specifications.md#parameter-and-state-fields)
to describe parameters and initial state.

## Passive elements

::: soromox.model.StrainCoordinate

::: soromox.model.CoordinateImpedance

::: soromox.model.ElasticTendon
