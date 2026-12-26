"""Resolve mechanical capabilities, inputs and result shapes before evaluation."""

from dataclasses import fields as dataclass_fields
from typing import Any

from ... import model as sm
from ..arrays import Control, Parameters, State
from ..queries import UnsupportedQueryError
from .types import DynamicsTerms

TERM_NAMES = tuple(field.name for field in dataclass_fields(DynamicsTerms))
KINEMATICS = ("forward_kinematics", "jacobian")
OPERATIONS = (
    *KINEMATICS,
    *TERM_NAMES,
    "forward_dynamics",
    "inverse_dynamics",
    "dynamics_terms",
)


def unsupported(model: sm.Model, name: str) -> str | None:
    """Check the first two supported fixed base families.

    Args:
        model: Resolved layout.
        name: Requested operation.

    Returns:
        Missing requirement or None for a supported binding.
    """
    if name not in OPERATIONS:
        return "unknown mechanical operation"
    spec = model.spec
    if any(
        j.parent_xform != sm.Transform() or j.child_xform != sm.Transform()
        for j in spec.joints
    ):
        return "joint mount transforms"
    if name not in KINEMATICS and any(
        not isinstance(p, sm.JointImpedance) for p in spec.passive_elements
    ):
        return "unsupported passive element"
    if (
        len(spec.links) == 1
        and spec.root.length is not None
        and spec.root_joint.kind == "fixed"
    ):
        gvs = model.link_layouts[0].spatial_discretization
        section = spec.root.cross_section
        if gvs is None or gvs.cells != 1 or gvs.basis is None or gvs.basis.order != 0:
            return "requires one constant strain cell"
        if (
            not isinstance(section, sm.CrossSection)
            or section.shape != "rectangular"
            or section.inner_dimensions
        ):
            return "requires a solid rectangular cross section"
        return None
    if (
        len(spec.links) == 2
        and all(link.length is None for link in spec.links)
        and all(j.kind == "revolute" for j in spec.joints)
    ):
        if (
            spec.connections[0].parent != spec.root.tip
            or spec.root.tip_transform is None
            or spec.root.tip_transform.rotation != sm.Transform().rotation
        ):
            return "requires an elbow at the unrotated upper link tip"
        return None
    return "requires a fixed rectangular rod or two revolute bodies"


def output_shape(
    name: str, count: int, nv: int, samples: tuple[int, ...] = ()
) -> tuple[int, ...] | DynamicsTerms[tuple[int, ...]]:
    """Describe one homogeneous result in world order.

    Args:
        name: Resolved operation.
        count: Number of worlds in the group.
        nv: Number of generalized velocities.
        samples: Optional sample axes after the world axis of a frame coordinate.

    Returns:
        Array dimensions or the four named dimensions for a combined query.
    """
    if name == "forward_kinematics":
        return (count, *samples, 4, 4)
    if name == "jacobian":
        return (count, *samples, 6, nv)
    vector = (count, nv)
    matrix = (count, nv, nv)
    if name == "dynamics_terms":
        return DynamicsTerms(matrix, vector, vector, vector)
    return matrix if name == "inertia_matrix" else vector


def inputs(
    run: Any,
    name: str,
    params: Parameters,
    state: State,
    argument: Any,
    target: Any,
    control: Control | None,
    tau: Any,
    acceleration: Any,
) -> tuple[Any, Any]:
    """Check operation inputs before dispatch.

    Args:
        run: Runtime owning the inputs.
        name: Operation name.
        params: Physical parameters.
        state: Current mechanical state.
        argument: Optional third positional argument to the query.
        target: Frame or per-model frames for kinematic queries.
        control: Optional zero-width commands.
        tau: Explicit applied generalized load.
        acceleration: Prescribed generalized acceleration for inverse dynamics.

    Returns:
        Validated frame target and external load or acceleration. A missing
        forward load denotes zero. Mixed Warp groups can supply a dictionary
        of native arrays with one or the local number of rows per model.

    Raises:
        TypeError: If an operand has the wrong type or precision.
        ValueError: If a shape or device does not match the runtime.
        UnsupportedQueryError: If a command requires actuator projection.
    """
    if not isinstance(params, Parameters) or not isinstance(state, State):
        raise TypeError("Expected Parameters and State")
    if argument is not None:
        if name in KINEMATICS and target is None:
            target = argument
        elif name == "inverse_dynamics" and acceleration is None:
            acceleration = argument
        elif name == "forward_dynamics" and control is None:
            control = argument
        else:
            raise TypeError(f"Duplicate or unexpected argument for {name}")
    if name in KINEMATICS and target is None:
        raise TypeError("Supply a target Frame")
    if name not in KINEMATICS and target is not None:
        raise TypeError("Unexpected target")
    if control is not None:
        if not isinstance(control, Control) or name != "forward_dynamics":
            raise TypeError("Control is only valid for forward_dynamics")
        if any(m.num_control_inputs for m in run.groups):
            raise UnsupportedQueryError(
                "Actuator projection is unavailable. Supply explicit generalized forces via tau"
            )
    if tau is not None and name != "forward_dynamics":
        raise TypeError("tau is only valid for forward_dynamics")
    if name == "inverse_dynamics" and acceleration is None:
        raise TypeError("inverse_dynamics requires acceleration")
    if name != "inverse_dynamics" and acceleration is not None:
        raise TypeError("acceleration is only valid for inverse_dynamics")
    field = "acceleration" if name == "inverse_dynamics" else "tau"
    vector = acceleration if name == "inverse_dynamics" else tau
    if vector is not None:
        grouped = isinstance(vector, dict)
        if grouped and (len(run.groups) == 1 or vector.keys() != run.groups.keys()):
            raise ValueError(f"Supply {field} for each distinct model")
        for model, ids in run.groups.items():
            value = vector[model] if grouped else vector
            run._ops.validate(run, value, field)
            count = len(ids) if grouped else run.num_worlds
            nv = model.num_generalized_velocities
            if value.shape not in ((1, nv), (count, nv)):
                raise ValueError(
                    f"Expected {field} with one or {count} rows and {nv} columns"
                )
    for data in (params, state):
        for (_, _owner, key), leaf in data._leaves.items():
            run._ops.validate(run, leaf, key)
    return target, vector
