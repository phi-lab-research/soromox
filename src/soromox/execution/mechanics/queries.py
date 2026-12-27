"""Resolve mechanical capabilities, inputs and result shapes before evaluation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields as dataclass_fields
from typing import TYPE_CHECKING, Any

from ...model import CrossSection, Frame, JointImpedance, Model, Transform
from ..arrays import Control, Parameters, State
from ..queries import ErrorPolicy, Query, UnsupportedQueryError
from ..status import Status
from .types import DynamicsTerms

if TYPE_CHECKING:
    from ..runtime import ModelRuntime
    from ..warp.mechanics.workspace import Workspace

TERM_NAMES = tuple(field.name for field in dataclass_fields(DynamicsTerms))
KINEMATICS = ("forward_kinematics", "jacobian")
OPERATIONS = (
    *KINEMATICS,
    *TERM_NAMES,
    "forward_dynamics",
    "inverse_dynamics",
    "dynamics_terms",
)


def unsupported(model: Model, name: str) -> str | None:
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
    if name in KINEMATICS:
        for joint in spec.joints:
            if joint.kind not in ("fixed", "revolute", "prismatic"):
                return f"unsupported joint kind {joint.kind}"
        return None
    if any(
        j.parent_xform != Transform() or j.child_xform != Transform()
        for j in spec.joints
    ):
        return "joint mount transforms"
    if name not in KINEMATICS and any(
        not isinstance(p, JointImpedance) for p in spec.passive_elements
    ):
        return "unsupported passive element"
    if (
        len(spec.links) == 1
        and spec.root.length is not None
        and spec.root_joint.kind == "fixed"
    ):
        gvs = model.link_layouts[0].spatial_discretization
        cross_section = spec.root.cross_section
        if gvs is None or gvs.cells != 1 or gvs.basis is None or gvs.basis.order != 0:
            return "requires one constant strain cell"
        if (
            not isinstance(cross_section, CrossSection)
            or cross_section.shape != "rectangular"
            or cross_section.inner_dimensions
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
            or spec.root.tip_transform.rotation != Transform().rotation
        ):
            return "requires the second joint at the unrotated tip of the parent link"
        return None
    return "requires a fixed rectangular rod or a rigid serial chain with two revolute joints"


def output_shape(
    name: str, num_worlds: int, num_dofs: int, sample_shape: tuple[int, ...] = ()
) -> tuple[int, ...] | DynamicsTerms[tuple[int, ...]]:
    """Describe one homogeneous result in world order.

    Args:
        name: Resolved operation.
        num_worlds: Number of worlds in the group.
        num_dofs: Number of generalized velocities.
        sample_shape: Optional sample axes after the world axis of a frame coordinate.

    Returns:
        Array dimensions or the four named dimensions for a combined query.
    """
    if name == "forward_kinematics":
        return (num_worlds, *sample_shape, 4, 4)
    if name == "jacobian":
        return (num_worlds, *sample_shape, 6, num_dofs)
    vector = (num_worlds, num_dofs)
    matrix = (num_worlds, num_dofs, num_dofs)
    if name == "dynamics_terms":
        return DynamicsTerms(matrix, vector, vector, vector)
    return matrix if name == "inertia_matrix" else vector


def _validate_vector(runtime: ModelRuntime, field: str, value: Any) -> None:
    """Validate an external force or acceleration before any numerical work.

    Args:
        runtime: Owner of the world groups.
        field: Public operand name used in diagnostics.
        value: One native array or one array per model.

    Returns:
        None. Validate all groups before dispatch.

    Raises:
        TypeError: If the native array or precision is incompatible.
        ValueError: If the model keys, device or dimensions are incompatible.
    """
    grouped = isinstance(value, dict)
    if grouped and (len(runtime.groups) == 1 or value.keys() != runtime.groups.keys()):
        raise ValueError(f"Supply {field} for each distinct model")
    for model, world_ids in runtime.groups.items():
        array = value[model] if grouped else value
        runtime._ops.validate(runtime, array, field)
        num_worlds = len(world_ids) if grouped else runtime.num_worlds
        num_dofs = model.num_generalized_velocities
        if array.shape not in ((1, num_dofs), (num_worlds, num_dofs)):
            raise ValueError(
                f"Expected {field} with one or {num_worlds} rows and {num_dofs} columns"
            )


class _MechanicalQuery(Query):
    """Validate shared operands and handle per-world diagnostics."""

    def _execute(
        self,
        params: Parameters,
        state: State,
        *,
        target: Frame | dict[Model, Frame] | None = None,
        generalized_input: Any = None,
        errors: ErrorPolicy,
        workspace: Workspace | None,
        out: Any,
        status: Status | None,
    ) -> Any:
        """Dispatch normalized operands to the selected backend.

        Args:
            params: Physical parameters.
            state: Current mechanical state.
            target: Frame or per-model frames for a kinematic query.
            generalized_input: Validated force or prescribed acceleration.
            errors: Raise on the host or return diagnostics.
            workspace: Optional Warp scratch buffers.
            out: Optional Warp result buffers.
            status: Optional Warp diagnostics.

        Returns:
            Query value and, in return mode, the device status.

        Raises:
            TypeError: If the primary operands have the wrong type.
            ValueError: If an operand belongs to another runtime or the error policy is invalid.
            UnsupportedQueryError: If the backend cannot accept caller storage.
        """
        if errors not in ("raise", "return"):
            raise ValueError("Choose errors='raise' or errors='return'")
        if not isinstance(params, Parameters) or not isinstance(state, State):
            raise TypeError("Expected Parameters and State")
        for data in (params, state):
            if data.runtime is not self.runtime:
                raise ValueError("Operands must belong to this runtime")
            for (_, _, key), leaf in data._leaves.items():
                self.runtime._ops.validate(self.runtime, leaf, key)
        value, diagnostics = self.evaluate(
            params,
            state,
            target=target,
            generalized_input=generalized_input,
            workspace=workspace,
            out=out,
            status=status,
        )
        if errors == "return":
            return value, diagnostics
        diagnostics.raise_if_failed()
        return value


class _KinematicsQuery(_MechanicalQuery):
    """Evaluate a pose or Jacobian at the requested frame."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        target: Frame | dict[Model, Frame],
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Evaluate a pose or Jacobian at the requested frame.

        Args:
            params: Physical parameters of the bound runtime.
            state: Current configuration and velocities.
            target: Frame or per-model frames, including optional sample axes.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Native results in world order, grouped by model for mixed layouts,
            optionally paired with diagnostics.
        """
        if target is None:
            raise TypeError("Supply a target Frame")
        return self._execute(
            params,
            state,
            target=target,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )


class _TermsQuery(_MechanicalQuery):
    """Evaluate a mechanical term or the complete set of terms."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Evaluate a mechanical term or the complete set of terms.

        Args:
            params: Physical parameters of the bound runtime.
            state: Current configuration and velocities.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Native results in world order, grouped by model for mixed layouts,
            optionally paired with diagnostics.
        """

        return self._execute(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )


class _ForwardDynamicsQuery(_MechanicalQuery):
    """Solve for generalized acceleration."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        external_force: Any = None,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Solve for generalized acceleration.

        Args:
            params: Physical parameters of the bound runtime.
            state: Current configuration and velocities.
            control: Optional empty commands until actuator projection is available.
            external_force: Applied generalized effort conjugate to velocity, with shape
                ``(1, nv)`` or ``(W, nv)``, or a dictionary by model. Defaults to zero.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Native results in world order, grouped by model for mixed layouts,
            optionally paired with diagnostics.
        """
        if control is not None:
            if not isinstance(control, Control):
                raise TypeError("Expected Control")
            if control.runtime is not self.runtime:
                raise ValueError("Operands must belong to this runtime")
            if any(model.num_control_inputs for model in self.runtime.groups):
                raise UnsupportedQueryError(
                    "Actuator projection is unavailable. Supply external_force instead"
                )
        if external_force is not None:
            _validate_vector(self.runtime, "external_force", external_force)
        return self._execute(
            params,
            state,
            generalized_input=external_force,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )


class _InverseDynamicsQuery(_MechanicalQuery):
    """Compute the total effort for a prescribed acceleration."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        acceleration: Any,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Compute the total effort for a prescribed acceleration.

        Args:
            params: Physical parameters of the bound runtime.
            state: Current configuration and velocities.
            acceleration: Native acceleration array of shape ``(1, nv)`` or ``(W, nv)``, or a dictionary by model.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Native results in world order, grouped by model for mixed layouts,
            optionally paired with diagnostics.
        """
        if acceleration is None:
            raise TypeError("inverse_dynamics requires acceleration")
        _validate_vector(self.runtime, "acceleration", acceleration)
        return self._execute(
            params,
            state,
            generalized_input=acceleration,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )


def bind(runtime: ModelRuntime, name: str, evaluate: Callable) -> Query:
    """Bind the public signature for a validated mechanical operation.

    Args:
        runtime: Owner of the query.
        name: Supported operation name.
        evaluate: Native evaluator consuming normalized inputs.

    Returns:
        A callable with only the primary operands of the selected family.
    """
    if name in KINEMATICS:
        return _KinematicsQuery(runtime, name, evaluate)
    if name == "forward_dynamics":
        return _ForwardDynamicsQuery(runtime, name, evaluate)
    if name == "inverse_dynamics":
        return _InverseDynamicsQuery(runtime, name, evaluate)
    return _TermsQuery(runtime, name, evaluate)
