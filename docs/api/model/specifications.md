# Specifications

::: soromox.model.ModelSpec

::: soromox.model.LinkSpec

::: soromox.model.JointSpec

::: soromox.model.Connection

::: soromox.model.Closure

::: soromox.model.InertiaSpec

::: soromox.model.diagonal_inertia

## Parameter and state fields

Use these fields for the parameters of a custom actuator model or routing
profile and for the initial state of an actuator.

::: soromox.model.FieldSpec

## Model factories

The factories in `soromox.model.presets` return physical specifications.
`pendulum` uses uniform slender rods, `planar_hsa` describes the effective
backbone at a fixed motor setting, and `helicoidal` uses supplied effective
section properties and rest twist. Supply calibrated properties for the
operating point. These reductions omit the motor law and strand homogenization.

::: soromox.model.presets.pendulum

::: soromox.model.presets.planar_hsa

::: soromox.model.presets.helicoidal
