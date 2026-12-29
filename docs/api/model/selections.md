# Handles and selections

Use [model indexing](../../user-guide/modeling/selections.md) to obtain
these views. The [resolved layouts](layouts.md) supply the coordinate
slices for individual links and joints.

| Expression | Result |
|---|---|
| `model[link]`, `model[joint]` | A link or joint view with its layout and frames |
| `model[coordinate]` | The position and velocity slices of one coordinate in this build |
| `model[actuator]`, `model[inertia]` | A drive with command and state slices, or a mass with a bound frame |
| `model[start:end]` | An inclusive chain along the primary tree |
| `model[link, joint, ...]` | Configuration and velocity maps in request order |
| `model[actuator, ...]` | Command and actuator memory maps in request order |
| `model.parameters[link].density` | A physical field reference bound to this model |

::: soromox.model.Link
    options:
      show_bases: false

::: soromox.model.Joint
    options:
      show_bases: false

::: soromox.model.Actuator
    options:
      show_bases: false

::: soromox.model.Inertia
    options:
      show_bases: false

::: soromox.model.CoordinateView

::: soromox.model.CoordinateSelection

::: soromox.model.Chain

::: soromox.model.ActuatorSelection

::: soromox.model.ModelParameters

::: soromox.model.ParameterSelection

::: soromox.model.ParameterRef
