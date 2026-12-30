"""Explicit derivative requests, structured seeds and reusable products."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from inspect import signature
from math import isfinite
from threading import local
from typing import TYPE_CHECKING, Any, Self

from ..model import ParameterRef
from . import arrays as storage
from .queries import UnsupportedQueryError

if TYPE_CHECKING:
    from .runtime import ModelRuntime


@dataclass
class InputCotangents:
    """Reverse products in input storage order with shared rows summed.

    Each inactive operand has value None.

    Args:
        params: Parameter cotangents.
        state: State cotangents.
        control: Command cotangents.
        external_force: Generalized load cotangents.
        acceleration: Acceleration cotangents for inverse dynamics.
    """

    params: storage.Parameters | None = None
    """Parameter gradients with zeros for unselected fields of active parameters."""
    state: storage.State | None = None
    """State gradients in the input layout."""
    control: storage.Control | None = None
    """Command gradients with the original actuator and world axes."""
    external_force: Any = None
    """Load gradients in generalized velocity order."""
    acceleration: Any = None
    """Inverse dynamics gradients with respect to prescribed accelerations."""


class Linearization:
    """Reuse derivatives at one evaluation point until the recording closes.

    Attributes:
        modes: Products available at this point, "jvp" and/or "vjp".
    """

    def __init__(
        self,
        modes: tuple[str, ...],
        push: Callable[[dict[str, Any]], Any],
        pull: Callable[[Any], InputCotangents],
    ) -> None:
        """Retain the backend callbacks and their numerical data.

        Args:
            modes: Product names requested when binding the query.
            push: Map named input directions to an output direction.
            pull: Map an output cotangent to gradients of the active inputs.

        Returns:
            None. The recording owns the callbacks until close.
        """
        self.modes = modes
        self._push: Callable[[dict[str, Any]], Any] | None = push
        self._pull: Callable[[Any], InputCotangents] | None = pull

    def bind_jvp(self, **directions: Any) -> Any:
        """Prepare repeated Warp directional derivatives at this point.

        Args:
            **directions: Input direction buffers updated in place.

        Returns:
            A bound product valid while this linearization is open.
        """
        if self._runtime.backend != "warp":
            raise UnsupportedQueryError("Product binding requires Warp")
        return self._runtime._ops.bind_product(self, "jvp", **directions)

    def bind_vjp(self, *, seed: Any) -> Any:
        """Prepare repeated Warp transpose products at this point.

        Args:
            seed: Output cotangent buffers updated in place.

        Returns:
            A bound product valid while this linearization is open.
        """
        if self._runtime.backend != "warp":
            raise UnsupportedQueryError("Product binding requires Warp")
        return self._runtime._ops.bind_product(self, "vjp", seed=seed)

    def close(self) -> None:
        """Release both callbacks and their references to saved derivatives.

        Returns:
            None. Repeated calls are safe.
        """
        self._push = self._pull = None
        if hasattr(self, "_runtime"):
            self._runtime._recordings.discard(self)

    def __enter__(self) -> Self:
        """Use the recording for a sequence of products.

        Returns:
            This linearization.
        """
        return self

    def __exit__(self, *exc: object) -> None:
        """Release saved derivatives when leaving the context.

        Args:
            *exc: Exception type, value and traceback supplied by Python.

        Returns:
            None. Exceptions propagate to the caller.
        """
        self.close()

    def jvp(self, **directions: Any) -> Any:
        """Apply the Jacobian to one set of input directions.

        Args:
            **directions: Active input names mapped to tangents with the same
                storage shape, dtype and device. Omitted inputs contribute zero.

        Returns:
            Directional derivative with the structure of the query result.

        Raises:
            RuntimeError: If the recording is closed or "jvp" was not requested.
            ValueError: If a direction is outside the selection or has the wrong shape.
        """
        if self._push is None or "jvp" not in self.modes:
            raise RuntimeError("JVP unavailable or recording closed")
        return self._push(directions)

    def vjp(self, seed: Any) -> InputCotangents:
        """Apply a transpose product.

        Args:
            seed: Cotangent matching the primal result.

        Returns:
            Gradients of the active inputs. A shared input row receives the
            sum over all worlds that used it.

        Raises:
            RuntimeError: If the recording is closed or "vjp" was not requested.
            ValueError: If the seed structure or shapes differ from the result.
        """
        if self._pull is None or "vjp" not in self.modes:
            raise RuntimeError("VJP unavailable or recording closed")
        return self._pull(seed)


@dataclass(frozen=True)
class DifferentiableQuery:
    """Bind a runtime operation to its requested derivative products.

    Args:
        runtime: Prepared model and backend.
        name: Public query name.
        operation: Bound primal query or step.
        derivative_mode: Mixed, analytic or autodiff rule selection.
        modes: Requested JVP and VJP directions.
        wrt: Active operands or typed parameter references.
        coordinates: Storage or tangent coordinates for state derivatives.
    """

    runtime: ModelRuntime
    """Owner of the requested world batch."""
    name: str
    """Name of the bound operation."""
    operation: Callable[..., Any]
    """Callable that evaluates the primal result."""
    derivative_mode: str
    """Rule selection shared by all recordings from this query."""
    modes: tuple[str, ...]
    """Requested products, "jvp" and/or "vjp"."""
    wrt: tuple[str | ParameterRef, ...]
    """Active inputs. An empty tuple selects all supplied differentiable operands."""
    coordinates: str = "storage"
    """Representation of state perturbations and cotangents."""
    _cache: local = field(default_factory=local, init=False, compare=False, repr=False)
    """Private backend plans for the calling thread, excluding numerical partials."""

    def __post_init__(self) -> None:
        """Validate the input selection and backend rule coverage.

        Returns:
            None. Validation happens before numerical evaluation.

        Raises:
            ValueError: If the policy, products or input selection are invalid.
            UnsupportedQueryError: If the requested rules are missing.
        """
        if self.coordinates not in ("storage", "tangent"):
            raise ValueError("Choose storage or tangent coordinates")
        if self.derivative_mode not in ("mixed", "analytic", "autodiff"):
            raise ValueError("Choose mixed, analytic or autodiff")
        if not self.modes or not set(self.modes) <= {"jvp", "vjp"}:
            raise ValueError("Expected jvp and/or vjp")
        if any(not isinstance(ref, str) for ref in self.wrt):
            object.__setattr__(
                self,
                "wrt",
                tuple(
                    item
                    for ref in self.wrt
                    for item in (
                        (ref,) if isinstance(ref, str) else storage.expand_fields(ref)
                    )
                ),
            )
        targets = {
            ref if isinstance(ref, str) else storage.field_key(ref) for ref in self.wrt
        }
        if len(targets) != len(self.wrt):
            raise ValueError("Duplicate derivative input")
        for ref in self.wrt:
            if isinstance(ref, str):
                if (
                    ref not in signature(self.operation).parameters
                    or ref not in InputCotangents.__annotations__
                ):
                    raise ValueError(f"Invalid derivative operand {ref}")
            elif storage.field_key(ref)[0] not in self.runtime.groups:
                raise ValueError("Foreign derivative field")
        self.runtime._ops.products.check(self)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Evaluate the primal operation without recording derivatives.

        Args:
            *args: Positional arguments of the bound query or step.
            **kwargs: Named arguments forwarded to the same operation.

        Returns:
            The original operation result, including status when requested.
        """
        return self.operation(*args, **kwargs)

    def explain(self) -> dict[str, Any]:
        """Report the bound policy and available directions.

        Returns:
            Operation name, active inputs, backend and rule selection.
        """
        return {
            "operation": self.name,
            "backend": self.runtime.backend,
            "derivative_mode": self.derivative_mode,
            "modes": self.modes,
            "wrt": self.wrt,
            "coordinates": self.coordinates,
        }

    def linearize(self, *args: Any, **kwargs: Any) -> tuple[Any, Linearization]:
        """Evaluate once and retain the linear map.

        Keep the primal buffers intact until the recording closes. Use the
        recording as a context manager or call its close method after reuse.

        Args:
            *args: Positional primal operands.
            **kwargs: Named primal operands, including frame or external load.

        Returns:
            Primal result followed by a recording for repeated products.

        Raises:
            TypeError: If the arguments do not match the operation signature.
            ValueError: If an active operand is absent or None.
            UnsupportedQueryError: If status, errors, workspace or out is supplied,
                or a backend cannot record this operation.
            NumericalError: If the primal evaluation fails in a world.
        """
        return self._linearize(args, kwargs, None, 0.0)

    def linearize_at_offset(
        self, *args: Any, tangents: Mapping[str, Any], offset: float, **kwargs: Any
    ) -> tuple[Any, Linearization]:
        """Evaluate and differentiate a neighboring branch of a switching query.

        Use positive and negative offsets to inspect both event orders. Reduce
        the magnitude and check convergence of both the values and products.
        Distinct limiting values indicate a jump in the evaluated operation.

        Args:
            *args: Primal operands at the switch.
            tangents: Directions in input storage coordinates selecting the branch.
            offset: Signed nonzero scale for those directions.
            **kwargs: Named primal operands.

        Returns:
            Value and reusable derivative recording at the displaced inputs.

        Raises:
            ValueError: If the offset or directions are invalid.
            UnsupportedQueryError: If the query uses manifold tangent coordinates.
        """
        if not tangents or not isfinite(offset) or offset == 0:
            raise ValueError("Specify a direction and a finite nonzero offset")
        if self.coordinates != "storage":
            raise UnsupportedQueryError("Offset inputs require storage coordinates")
        return self._linearize(args, kwargs, tangents, offset)

    def smoothed_directional_derivative(
        self, *args: Any, tangents: Mapping[str, Any], radius: float, **kwargs: Any
    ) -> Any:
        """Differentiate the uniform moving average along a specified direction.

        For input x and direction d, average f(x + t d) over an interval
        of radius r. The derivative with respect to its center at zero is
        (f(x + r d) - f(x - r d)) / (2 r) when both endpoints are continuous.
        This includes jumps inside the interval. Changing d changes the
        averaging path, so the result is nonlinear in the supplied direction.

        Args:
            *args: Inputs at the center of the averaging interval.
            tangents: Directions in storage coordinates, one per active input.
            radius: Positive half width in units of the direction multiplier.
            **kwargs: Additional arguments of the primal operation.

        Returns:
            Slope of the averaged output in native storage, with the same
            structure as the primal output.

        Raises:
            ValueError: If the radius or directions are invalid.
            UnsupportedQueryError: If manifold tangent coordinates are requested.
            NumericalError: If an endpoint evaluation fails.
        """
        if not tangents or not isfinite(radius) or radius <= 0:
            raise ValueError("Specify a direction and a finite positive radius")
        if self.coordinates != "storage":
            raise UnsupportedQueryError("Averaging requires storage coordinates")
        left, _ = self._bind_inputs(args, kwargs, tangents, -radius)
        right, _ = self._bind_inputs(args, kwargs, tangents, radius)

        def slope(lower: Any, upper: Any) -> Any:
            """Apply the endpoint formula to native result leaves.

            Args:
                lower: Value at the negative offset.
                upper: Value at the positive offset.

            Returns:
                Derivative with the same output structure.
            """
            if isinstance(lower, storage.Data):
                return type(lower)(
                    lower.runtime,
                    {
                        key: slope(value, upper._leaves[key])
                        for key, value in lower._leaves.items()
                    },
                )
            if isinstance(lower, dict):
                return {key: slope(value, upper[key]) for key, value in lower.items()}
            if is_dataclass(lower):
                return type(lower)(
                    **{
                        f.name: slope(getattr(lower, f.name), getattr(upper, f.name))
                        for f in fields(lower)
                    }
                )
            if isinstance(lower, tuple):
                items = tuple(slope(a, b) for a, b in zip(lower, upper, strict=True))
                return items if type(lower) is tuple else type(lower)(*items)
            return self.runtime._ops.products.interval_slope(lower, upper, radius)

        return slope(self.operation(**left), self.operation(**right))

    def _linearize(
        self,
        args: tuple,
        kwargs: dict,
        tangents: Mapping[str, Any] | None,
        offset: float,
    ) -> tuple[Any, Linearization]:
        """Bind the selected leaves and record at the requested inputs.

        Args:
            args: Positional operands.
            kwargs: Named operands.
            tangents: Optional directions for branch selection.
            offset: Signed scale for the directions.

        Returns:
            Primal value and a recording at the same point.
        """
        values, active = self._bind_inputs(args, kwargs, tangents, offset)
        value, record = self._record(values, active)
        record._runtime = self.runtime
        if self.runtime.backend == "warp":
            self.runtime._recordings.add(record)
        return value, record

    def _bind_inputs(
        self,
        args: tuple,
        kwargs: dict,
        tangents: Mapping[str, Any] | None,
        offset: float,
    ) -> tuple[dict, dict]:
        """Validate the selected leaves and optionally shift the input point.

        Args:
            args: Positional operands.
            kwargs: Named operands.
            tangents: Optional directions for branch selection.
            offset: Signed scale for the directions.

        Returns:
            All primal inputs and the active subset at the requested point.
        """
        self.runtime._check_live()
        values = signature(self.operation).bind(*args, **kwargs).arguments
        if any(k in values for k in ("status", "errors", "workspace", "out")):
            raise UnsupportedQueryError("Linearize with independent eager outputs")
        active = {
            k: v
            for k, v in values.items()
            if k in InputCotangents.__annotations__ and v is not None
        }
        if self.wrt:
            names = {k if isinstance(k, str) else "params" for k in self.wrt}
            if not names <= active.keys():
                raise ValueError("Requested derivative input missing")
            active = {k: v for k, v in active.items() if k in names}
        if tangents is not None:
            selected, pack, unpack = inputs(self, active)
            directions = pack(tangents)
            active = unpack(
                tuple(
                    self.runtime._ops.products.add_offset(x, dx, offset)
                    if name in tangents
                    else x
                    for ((name, _), x), dx in zip(
                        selected.items(), directions, strict=True
                    )
                )
            )
            values.update(active)
        return values, active

    def _record(
        self, values: dict[str, Any], active: dict[str, Any]
    ) -> tuple[Any, Linearization]:
        """Compose native products with the selected coordinate maps.

        Args:
            values: All primal arguments.
            active: Selected differentiable arguments.

        Returns:
            The evaluated value and its local derivative map.
        """
        value, record = self.runtime._ops.products.linearize(self, values, active)
        if len(self.runtime.groups) > 1:
            return value, record
        model = self.runtime.models[0]
        if self.coordinates == "storage" or model.spec.root_joint.kind != "free":
            return value, record

        def transform_state_direction(
            base: storage.State, direction: storage.State, operation: str
        ) -> storage.State:
            """Transform a free root direction at the specified configuration.

            Args:
                base: Primal state at the input or output of the operation.
                direction: State tangent or cotangent in the source coordinates.
                operation: Lift, projection or the transpose of either map.

            Returns:
                State with transformed configuration and shared remaining fields.

            Raises:
                ValueError: If the state owner or configuration width differs.
            """
            if (
                not isinstance(direction, storage.State)
                or direction.runtime is not self.runtime
            ):
                raise ValueError("Expected a state direction for this runtime")
            target = base.v if operation in ("lift", "project_transpose") else base.q
            self.runtime._ops.validate(self.runtime, direction.q, "direction")
            if direction.q.shape != target.shape:
                raise ValueError("Direction has incorrect configuration width")
            q = self.runtime._ops.apply_configuration_operation(
                base.q, direction.q, operation, has_free_root=True
            )
            return storage.State(
                self.runtime, direction._leaves | {(model, None, "q"): q}
            )

        def push(directions: dict[str, Any]) -> Any:
            """Lift input perturbations and project the output variation.

            Args:
                directions: Named tangents in the requested coordinates.

            Returns:
                Output direction with state configurations in tangent coordinates.
            """
            if "state" in directions:
                directions["state"] = transform_state_direction(
                    values["state"], directions["state"], "lift"
                )
            result = record.jvp(**directions)
            return (
                transform_state_direction(value, result, "project")
                if isinstance(value, storage.State)
                else result
            )

        def pull(seed: Any) -> InputCotangents:
            """Transpose the output projection and the input lift.

            Args:
                seed: Cotangent matching the output in tangent coordinates.

            Returns:
                Input gradients with state cotangents in tangent coordinates.
            """
            if isinstance(value, storage.State):
                seed = transform_state_direction(value, seed, "project_transpose")
            result = record.vjp(seed)
            if result.state is not None:
                result.state = transform_state_direction(
                    values["state"], result.state, "lift_transpose"
                )
            return result

        return value, Linearization(self.modes, push, pull)

    def jvp(
        self, *args: Any, tangents: Mapping[str, Any], **kwargs: Any
    ) -> tuple[Any, Any]:
        """Compute one directional product.

        Args:
            *args: Primal inputs.
            tangents: Mapping of input names to tangent containers.
            **kwargs: Named inputs.

        Returns:
            Primal result and its directional derivative in matching layouts.

        Raises:
            RuntimeError: If "jvp" was not requested.
            ValueError: If a direction does not match an active input.
        """
        value, record = self.linearize(*args, **kwargs)
        with record:
            return value, record.jvp(**tangents)

    def vjp(self, *args: Any, seed: Any, **kwargs: Any) -> tuple[Any, InputCotangents]:
        """Compute one transpose product.

        Args:
            *args: Primal inputs.
            seed: Output cotangent.
            **kwargs: Named inputs.

        Returns:
            Primal result and input cotangents with shared rows summed.

        Raises:
            RuntimeError: If "vjp" was not requested.
            ValueError: If the seed does not match the result.
        """
        value, record = self.linearize(*args, **kwargs)
        with record:
            return value, record.vjp(seed)


def inputs(
    binding: DifferentiableQuery, active: dict[str, Any]
) -> tuple[
    dict[tuple[str, tuple | None], Any],
    Callable[[Mapping[str, Any]], tuple[Any, ...]],
    Callable[..., dict[str, Any]],
]:
    """Select storage leaves and build the inverse packing operation.

    Args:
        binding: Query derivative selection.
        active: Primal operands requested by the caller.

    Returns:
        Ordered mapping from (operand name, leaf key) to native array,
        a tangent packer and a callable that rebuilds inputs or gradients.
    """
    refs = {storage.field_key(k) for k in binding.wrt if not isinstance(k, str)}

    def entries(data: Any) -> dict[tuple | None, Any]:
        """Select storage leaves of an active argument.

        Args:
            data: Structured input or a single native array.

        Returns:
            Selected leaves in storage order, using None for a bare array.
        """
        if isinstance(data, storage.Data):
            return {
                k: x
                for k, x in data._leaves.items()
                if not isinstance(data, storage.Parameters) or not refs or k in refs
            }
        return {None: data}

    selected = {
        (name, key): x
        for name, data in active.items()
        for key, x in entries(data).items()
    }

    def unpack(arrays: Sequence[Any], *, gradients: bool = False) -> dict[str, Any]:
        """Rebuild active arguments from a sequence of selected leaves.

        Args:
            arrays: Native arrays in the order of the selection.
            gradients: Fill unselected fields with zeros instead of primal values.

        Returns:
            Containers keyed by operand name, referencing the supplied arrays.

        Raises:
            ValueError: If the number of arrays differs from the selection.
        """
        result = dict(active)
        for name, data in active.items():
            if isinstance(data, storage.Data):
                result[name] = (
                    data.tangent()
                    if gradients
                    else type(data)(data.runtime, data._leaves.copy())
                )
        for (name, key), array in zip(selected, arrays, strict=True):
            if key is None:
                result[name] = array
            else:
                result[name]._leaves[key] = array
        return result

    def pack(directions: Mapping[str, Any]) -> tuple[Any, ...]:
        """Validate and flatten one set of input directions.

        Args:
            directions: Tangent containers or native arrays keyed by operand.

        Returns:
            Native leaves in selection order with zeros for omitted operands.

        Raises:
            ValueError: If the names, container owners or shapes do not match.
        """
        if not directions.keys() <= active.keys():
            raise ValueError("Direction outside selected inputs")
        seeds = []
        for (name, key), x in selected.items():
            if name not in directions:
                seeds.append(binding.runtime._ops.products.zeros_like(x))
                continue
            data = directions[name]
            if key is not None:
                if (
                    not isinstance(data, type(active[name]))
                    or data.runtime is not binding.runtime
                ):
                    raise ValueError("Tangent must match its primal")
                data = data._leaves[key]
            binding.runtime._ops.validate(binding.runtime, data, "direction")
            if data.shape != x.shape:
                raise ValueError("Direction shape mismatch")
            seeds.append(data)
        return tuple(seeds)

    return selected, pack, unpack
