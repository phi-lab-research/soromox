"""Prepare backend bindings without tracing or launching a simulation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import isfinite
from threading import local
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast
from weakref import WeakKeyDictionary, WeakSet

import numpy as np

from .. import control as feedback
from . import backends, defaults
from .arrays import Control, Parameters, State, import_tree
from .constraints import ConstrainedDynamics, collect_constraint_owners
from .constraints import projection_tolerance as resolve_projection_tolerance
from .derivatives import DifferentiableQuery
from .integration import IntegrationMethod, Integrator
from .integration.projection import ConstrainedIntegrator
from .integration.protocols import SolverT
from .model_replacement import ModelReplacementResult
from .queries import ErrorPolicy, Query, UnsupportedQueryError
from .status import Status
from .worlds import group_worlds

if TYPE_CHECKING:
    from jax.sharding import Mesh

    from ..model import Frame, Model, ParameterRef, Span
    from ..model.actuation.transmissions.routing import CustomProfile
    from .warp.mechanics.workspace import Workspace


_Array = TypeVar("_Array")


class ModelRuntime(ConstrainedDynamics):
    """Bind built models and their world order to one execution backend."""

    def __init__(
        self,
        models: Sequence[Model],
        *,
        backend: str,
        device: str | Mesh | None = None,
        dtype: str = "float32",
        num_threads: int | None = None,
        forward_dynamics_solver: str = "dense",
        max_concurrent_loads: int | None = None,
    ) -> None:
        """Prepare layout and device metadata.

        Args:
            models: One built model per world.
            backend: Explicit numerical backend.
            device: Backend device name, local JAX world mesh or default device.
            dtype: Floating point precision, float32 or float64.
            num_threads: Maximum CPU workers for Warp mechanics. Defaults to the
                available CPUs, capped by world count. One runs inline. Leave
                unset on JAX and CUDA.
            forward_dynamics_solver: Use "dense" for Cholesky or "recursive" for
                direct elimination of joint and strain coordinates.
            max_concurrent_loads: Maximum number of constraint loads Warp solves at
                once per world. Defaults to one on CPU and all loads on CUDA.
        """
        self.models = tuple(models)
        self.groups = group_worlds(self.models)
        self.num_worlds = len(self.models)
        if backend == "jax" and len(self.groups) > 1:
            raise UnsupportedQueryError(
                "jax requires one built model repeated across homogeneous worlds"
            )
        if dtype not in ("float32", "float64"):
            raise ValueError("Choose float32 or float64")
        if forward_dynamics_solver not in ("dense", "recursive"):
            raise ValueError("forward_dynamics_solver must be 'dense' or 'recursive'")
        if max_concurrent_loads is not None:
            if type(max_concurrent_loads) is not int or max_concurrent_loads < 1:
                raise ValueError("max_concurrent_loads must be a positive integer")
            if backend != "warp":
                raise ValueError("max_concurrent_loads requires Warp")
        self.max_concurrent_loads = max_concurrent_loads
        self._forward_dynamics_solver = forward_dynamics_solver
        self.dtype = dtype
        self.constraint_owners = {
            model: collect_constraint_owners(model) for model in self.groups
        }
        self.has_constraints = any(self.constraint_owners.values())
        self.backend = backend
        self._ops = backends.load_backend(backend)
        self.device = self._ops.select_device(device, dtype)
        self._device_selector = device
        if num_threads is not None and (
            type(num_threads) is not int or num_threads < 1
        ):
            raise ValueError("num_threads must be a positive integer")
        self._num_threads, self._cpu_pool = self._ops.configure_workers(
            self.device, self.num_worlds, num_threads
        )
        self._queries: dict[str, Query] = {}
        self._retired = False
        self._workspaces = local()
        if backend == "warp":
            self._derivative_cache = self._ops.create_derivative_cache()
        self._recordings: WeakSet = WeakSet()
        self._mount_worlds: WeakKeyDictionary[Model, tuple[int, ...]] = (
            WeakKeyDictionary()
        )
        self._frame_rows: dict[Model, tuple[int, ...]] = {}
        self._capacity: dict[tuple, Any] = {}

    def _check_live(self) -> None:
        """Reject bindings from a completed design replacement."""
        if self._retired:
            raise RuntimeError("Runtime retired by a model replacement")

    def replace_models(
        self,
        replacements: Mapping[int, Model],
        params: Parameters,
        state: State,
        control: Control,
    ) -> ModelReplacementResult:
        """Change the models assigned to selected worlds on Warp.

        Finish pending readers and close linearizations first. Success retires
        this runtime. Failure leaves it usable. Selected worlds start from
        model defaults. All worlds keep their global IDs, and unselected
        worlds retain their parameters, state and commands.

        Args:
            replacements: Global world IDs mapped to built models.
            params: Current physical parameters.
            state: Accepted state, also the entry buffer for graph reuse.
            control: Current commands.

        Returns:
            New runtime, parameters, state, control and replacement statistics.

        Raises:
            UnsupportedQueryError: If the backend is not Warp.
            ValueError: If a world ID, model or operand is invalid.
            RuntimeError: If the runtime is retired, recording or capturing.
        """
        self._check_live()
        if self.backend != "warp":
            raise UnsupportedQueryError("Model replacement requires Warp")
        return self._ops.replace_models(self, replacements, params, state, control)

    @property
    def num_threads(self) -> int | None:
        """Return the effective worker limit for Warp CPU mechanics.

        Returns:
            Maximum concurrent world ranges, or None on JAX and CUDA.
        """
        return self._num_threads

    @property
    def forward_dynamics_solver(self) -> str:
        """Return the method bound to forward dynamics and integration stages.

        Returns:
            The fixed solver choice for all model groups in this runtime.
        """
        return self._forward_dynamics_solver

    @classmethod
    def from_models(
        cls,
        models: Sequence[Model],
        *,
        backend: str,
        device: str | Mesh | None = None,
        dtype: str = "float32",
        num_threads: int | None = None,
        forward_dynamics_solver: str = "dense",
        max_concurrent_loads: int | None = None,
    ) -> ModelRuntime:
        """Bind an ordered batch of built models.

        Args:
            models: World order. Repeat a model to share its layout.
            backend: Explicit numerical backend.
            device: Backend device name, local JAX world mesh or default device.
            dtype: Floating point precision.
            num_threads: Maximum CPU workers for Warp mechanics. Defaults to the
                available CPUs, capped by world count. One runs inline. Leave
                unset on JAX and CUDA.
            forward_dynamics_solver: Use "dense" for Cholesky or "recursive" for
                direct elimination of joint and strain coordinates.
            max_concurrent_loads: Maximum number of constraint loads Warp solves at
                once per world. Defaults to one on CPU and all loads on CUDA.

        Returns:
            A runtime with stable global world IDs.
        """
        return cls(
            models,
            backend=backend,
            device=device,
            dtype=dtype,
            num_threads=num_threads,
            forward_dynamics_solver=forward_dynamics_solver,
            max_concurrent_loads=max_concurrent_loads,
        )

    def query(
        self,
        name: str,
        *,
        derivative_mode: str = "mixed",
        modes: tuple[str, ...] = (),
        wrt: tuple[str | ParameterRef, ...] = (),
        coordinates: str = "storage",
    ) -> Query | DifferentiableQuery:
        """Resolve all structural requirements before any numerical launch.

        Args:
            name: Runtime operation name. Request "step" on a bound integrator.
            derivative_mode: Use "mixed" to combine rules, "analytic" to require
                analytical coverage or "autodiff" for automatic differentiation.
            modes: Request "jvp", "vjp" or both. An empty tuple selects both
                when another derivative option is set.
            wrt: Operand names or parameter references. An empty
                tuple selects every differentiable input supplied at evaluation.
            coordinates: Use "storage" for the stored configuration or "tangent"
                for perturbations in generalized velocity coordinates.

        Returns:
            The primal callable with default options. Requesting products, inputs
            or a nondefault policy returns a differentiable query.

        Raises:
            ValueError: If the policy, product names or input selection are invalid.
            UnsupportedQueryError: If the operation, layout or rules are unsupported.
        """
        self._check_live()
        if name == "step":
            raise UnsupportedQueryError(
                "Bind an integrator with a method and dt before requesting step"
            )
        if name not in self._queries:
            for model, world_ids in self.groups.items():
                reason = self._ops.unsupported(model, name)
                if reason:
                    raise UnsupportedQueryError(
                        f"{self.backend} {name}, model {model.spec.root.name}, worlds {world_ids}: {reason}"
                    )
            self._queries[name] = self._ops.resolve(self, name)
        if coordinates != "storage" or modes or wrt or derivative_mode != "mixed":
            return DifferentiableQuery(
                self,
                name,
                self._queries[name],
                derivative_mode,
                tuple(modes or ("jvp", "vjp")),
                tuple(wrt),
                coordinates,
            )
        return self._queries[name]

    def explain(self, name: str) -> dict:
        """Inspect a query without launching it.

        Args:
            name: Public query name.

        Returns:
            Resolved binding or an explanation of missing support.
        """
        try:
            return self.query(name).explain()
        except UnsupportedQueryError as error:
            return {
                "operation": name,
                "backend": self.backend,
                "unsupported": str(error),
            }

    def parameters(self) -> Parameters:
        """Create the model's physical inputs.

        Returns:
            Shared defaults with one leaf per editable field.
        """
        self._check_live()
        return defaults.parameters(self)

    def state(self, params: Parameters, **fields: Any) -> State:
        """Initialize independent state rows.

        Args:
            params: Physical inputs belonging to this runtime.
            **fields: Optional initial q, v and actuator_state arrays.

        Returns:
            Initialized state for every world.
        """
        if not isinstance(params, Parameters) or params.runtime is not self:
            raise ValueError("Expected parameters of this runtime")
        self._check_live()
        state = defaults.state(self)
        return cast(State, state.at.set(**fields)) if fields else state

    def control(self, **fields: Any) -> Control:
        """Initialize commands by actuator name or packed u.

        Args:
            **fields: Native command arrays.

        Returns:
            Control inputs in actuator order.
        """
        self._check_live()
        control = defaults.control(self)
        return cast(Control, control.at.set(**fields)) if fields else control

    def import_arrays(self, tree: Any, *, copy: bool = True) -> Any:
        """Explicitly import arrays before tracing or capture.

        Args:
            tree: Native or DLPack arrays in lists, tuples or dictionaries.
            copy: Require independent storage. With false require an exact alias.

        Returns:
            Arrays on this runtime's backend and device.
        """
        self._check_live()
        return import_tree(self, tree, copy)

    def status(self) -> Any:
        """Initialize an empty diagnostic record.

        Returns:
            Success codes for every world.
        """
        self._check_live()
        return self._ops.status(self)

    def frame_samples(self, frame: Any) -> Any:
        """Expand material coordinates without changing the sample axis.

        Args:
            frame: Material frame on a rod in a single model.

        Returns:
            Native abscissas or fractions with shape (W,) or (W, S).
        """
        self._check_live()
        if frame.coordinate is None:
            raise ValueError("Expected material coordinates")
        if len(self.groups) != 1:
            raise ValueError("Frame sampling requires a single model")
        self.models[0][frame.owner]
        values = self._ops.array(self, frame.coordinate)
        num_worlds = self.num_worlds
        if values.ndim == 0:
            values = values.reshape((1,))
        if values.shape[0] not in (1, num_worlds):
            raise ValueError("Invalid frame world count")
        return self._ops.broadcast(values, num_worlds)

    def forward_kinematics(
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
        """Compute world poses.

        Args:
            params: Physical inputs.
            state: Current state.
            target: Frame or grid of frames, or a dictionary keyed by model.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Native world poses, optionally paired with status.
        """
        return self.query("forward_kinematics")(
            params,
            state,
            target,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )

    def jacobian(
        self,
        params: Parameters,
        state: State,
        target: Frame | dict[Model, Frame],
        *,
        expressed_in: str = "world",
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Compute angular and origin velocity Jacobians.

        Args:
            params: Physical inputs.
            state: Current state.
            target: Frame or grid of frames, or a dictionary keyed by model.
            expressed_in: World or local axes.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Native angular and origin velocity Jacobians, optionally paired with status.
        """
        return self.query("jacobian")(
            params,
            state,
            target,
            expressed_in=expressed_in,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )

    def jacobian_time_derivative(
        self,
        params: Parameters,
        state: State,
        target: Frame,
        *,
        expressed_in: str = "world",
    ) -> Any:
        """Differentiate a frame Jacobian along the instantaneous velocity.

        Args:
            params: Fixed physical parameters.
            state: Current state.
            target: Material or joint frame.
            expressed_in: World or local axes.

        Returns:
            Time derivative including rotation of the chosen axes.
        """
        query = self.query(
            "jacobian", modes=("jvp",), wrt=("state",), coordinates="tangent"
        )
        direction = state.tangent(q=state.v, coordinates="tangent")
        return query.jvp(
            params,
            state,
            target,
            expressed_in=expressed_in,
            tangents={"state": direction},
        )[1]

    def strain(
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
        """Sample total reference plus deformation strain.

        Args:
            params: Physical fields.
            state: Current configuration.
            target: Link base, tip or fractional grid, keyed by model for mixed worlds.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Strain of shape (W, *samples, 6) in material axes, optionally
            paired with status. Angular strain in rad/m comes first, followed
            by dimensionless translational strain.
        """
        return self.query("strain")(
            params,
            state,
            target,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )

    def cross_section_contours(
        self,
        params: Parameters,
        state: State,
        target: Frame | dict[Model, Frame],
        *,
        points: int = 32,
        errors: ErrorPolicy = "raise",
    ) -> Any | tuple[Any, Status]:
        """Sample the outer boundary of a uniform rod cross section.

        Args:
            params: Current physical dimensions and cross section angles.
            state: Current configuration and velocities.
            target: Material frame or grid, one per model for heterogeneous worlds.
            points: Number of vertices around each contour, divisible by four.
            errors: Use "raise" for a host check or "return" for device diagnostics.

        Returns:
            Native world positions in meters shaped (worlds, *samples, points, 3),
            grouped by model for mixed layouts, optionally paired with pose status.

        Raises:
            ValueError: If the vertex count, model keys or error policy are invalid.
            UnsupportedQueryError: If a frame lacks a uniform rod cross section.
            NumericalError: If a pose fails and errors is "raise".
        """
        return self.query("cross_section_contours")(
            params, state, target, points=points, errors=errors
        )

    def inertia_matrix(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Compute the generalized inertia matrix.

        Args:
            params: Physical inputs for this runtime.
            state: Current configurations and velocities.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Inertia of shape ``(W, nv, nv)`` in velocity order.
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("inertia_matrix")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def coriolis_force(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Compute Coriolis and centrifugal effort.

        Args:
            params: Physical inputs for this runtime.
            state: Current configurations and velocities.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            The product ``C(q, v) @ v`` of shape ``(W, nv)``, excluding gravity.
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("coriolis_force")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def gravity_force(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Compute the generalized effort required to balance gravity.

        Args:
            params: Physical inputs for this runtime.
            state: Current configurations and velocities.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Gravity compensation of shape ``(W, nv)`` in velocity order.
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("gravity_force")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def passive_force(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Compute the effort required to balance passive loads.

        Args:
            params: Physical inputs for this runtime.
            state: Current configurations and velocities.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Rod elasticity and joint spring and damping effort of shape ``(W, nv)``.
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("passive_force")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def stiffness_matrix(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Derivative of elastic compensation in velocity coordinates.

        Args:
            params: Physical inputs.
            state: Current configuration and velocity.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Matrix of shape (W, nv, nv) in velocity order.
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("stiffness_matrix")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def damping_matrix(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Derivative of passive effort with respect to velocity.

        Args:
            params: Physical inputs.
            state: Current configuration and velocity.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Matrix of shape (W, nv, nv) in velocity order.
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("damping_matrix")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def coriolis_matrix(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Half the velocity derivative of the quadratic Coriolis effort.

        Args:
            params: Physical inputs.
            state: Current configuration and velocity.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Matrix of shape (W, nv, nv) in velocity order.
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("coriolis_matrix")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def elastic_force(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Restoring compensation including preload.

        Args:
            params: Physical inputs.
            state: Current configuration and velocity.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Generalized effort of shape (W, nv).
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("elastic_force")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def damping_force(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Viscous compensation.

        Args:
            params: Physical inputs.
            state: Current configuration and velocity.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Generalized effort of shape (W, nv).
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("damping_force")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def kinetic_energy(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Kinetic energy including joint armature.

        Args:
            params: Physical inputs.
            state: Current configuration and velocity.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Energy in joules of shape (W,).
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("kinetic_energy")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def gravitational_energy(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Gravitational potential relative to the world origin.

        Args:
            params: Physical inputs.
            state: Current configuration and velocity.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Energy in joules of shape (W,).
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("gravitational_energy")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def elastic_energy(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Elastic energy relative to the unloaded strains and joint rest positions.

        Args:
            params: Physical inputs.
            state: Current configuration and velocity.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Energy in joules of shape (W,).
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("elastic_energy")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def potential_energy(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Sum of elastic and gravitational energy.

        Args:
            params: Physical inputs.
            state: Current configuration and velocity.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Energy in joules of shape (W,).
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("potential_energy")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def total_energy(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Sum of kinetic and potential energy.

        Args:
            params: Physical inputs.
            state: Current configuration and velocity.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Energy in joules of shape (W,).
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("total_energy")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def dynamics_terms(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Assemble inertia and all three force terms together.

        Args:
            params: Physical inputs for this runtime.
            state: Current configurations and velocities.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            One ``DynamicsTerms`` with the signs in ``M @ a + Cv + G + P = tau``.
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("dynamics_terms")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def static_residual(
        self,
        params: Parameters,
        state: State,
        *,
        errors: ErrorPolicy = "raise",
        workspace: Workspace | None = None,
        out: Any = None,
        status: Status | None = None,
    ) -> Any:
        """Effort needed to hold the configuration under gravity and elasticity.

        Args:
            params: Physical inputs.
            state: Configuration. Velocity is ignored.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Generalized effort of shape (W, nv).
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("static_residual")(
            params, state, errors=errors, workspace=workspace, out=out, status=status
        )

    def inverse_dynamics(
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
        """Compute the total generalized effort for a prescribed acceleration.

        Both forward solvers use the same recursive inverse dynamics.

        Args:
            params: Physical inputs for this runtime.
            state: Current configurations and velocities.
            acceleration: Native array of shape ``(1, nv)`` or ``(W, nv)``, or a mapping
                by model for mixed worlds.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Required ``M @ acceleration + Cv + G + P`` of shape ``(W, nv)``,
            before subtracting known external loads.
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("inverse_dynamics")(
            params,
            state,
            acceleration,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )

    def forward_dynamics(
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
        """Solve ``M @ a = actuation_force + external_force - Cv - G - P`` for generalized accelerations.

        Args:
            params: Physical inputs.
            state: Current state.
            control: Commands, defaulting to zero. Filtered channels use the current actuator state.
            external_force: Applied generalized effort conjugate to velocity, with shape
                ``(1, nv)`` or ``(W, nv)``, or a dictionary by model. Defaults to zero.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers. Supply float64 buffers to retain
                the solve precision with float32 inputs. Defaults to runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Acceleration of shape ``(W, nv)`` per model, optionally paired with status.
        """
        return self.query("forward_dynamics")(
            params,
            state,
            control,
            external_force=external_force,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )

    def inertia_product(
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
        """Apply the generalized inertia to an acceleration.

        Args:
            params: Physical inputs for this runtime.
            state: Current configurations and velocities.
            acceleration: Native array of shape ``(1, nv)`` or ``(W, nv)``, or a mapping
                by model for mixed worlds.
            errors: Use "raise" for a host check or "return" for device diagnostics.
            workspace: Reusable Warp scratch for this query and frame selection.
            out: Independent Warp result buffers in runtime precision.
            status: Warp diagnostics in global world order.

        Returns:
            Required ``M @ acceleration`` of shape ``(W, nv)``,
            in velocity order.
            Mixed Warp results use model keys. With ``errors="return"``,
            the result is paired with diagnostics in global world order.
        """
        return self.query("inertia_product")(
            params,
            state,
            acceleration,
            errors=errors,
            workspace=workspace,
            out=out,
            status=status,
        )

    def actuation_matrix(
        self, params: Parameters, state: State, *, errors: ErrorPolicy = "raise"
    ) -> Any:
        """Evaluate the effort projection in velocity by effort order.

        Args:
            params: Physical fields.
            state: Current configuration, velocity and actuator state.
            errors: Raise on failure or return device status.

        Returns:
            Native arrays in world order, optionally paired with diagnostics.
        """
        return self.query("actuation_matrix")(params, state, errors=errors)

    def update_route_profile(
        self,
        params: Parameters,
        span: Span,
        profile: CustomProfile | Sequence[CustomProfile],
        *,
        model: Model | None = None,
    ) -> Parameters:
        """Resample custom routing without rebuilding the mechanism.

        Args:
            params: Physical inputs belonging to this runtime.
            span: Authored custom span to edit.
            profile: One shared profile or one per local world. Sampling runs
                on the host before tracing or recording device work.
            model: Owner if several models use the same span.

        Returns:
            Updated parameters for mechanics and geometry queries.

        Raises:
            ValueError: If ownership, sample counts or attachments disagree.
        """
        self._check_live()
        matches = [
            m
            for m in self.groups
            if (model is None or model is m) and span in defaults.custom_spans(m)
        ]
        if params.runtime is not self or len(matches) != 1:
            raise ValueError("Select exactly one model with this custom span")
        owner = matches[0]
        profiles = profile if isinstance(profile, Sequence) else (profile,)
        if len(profiles) not in (1, len(self.groups[owner])):
            raise ValueError("Expected one shared profile or one per local world")
        values = np.stack(
            [defaults.profile_samples(owner, span, item) for item in profiles]
        )
        key = defaults.custom_spans(owner)[span]
        return Parameters(self, {**params._leaves, key: self._ops.array(self, values)})

    def route_geometry(
        self,
        params: Parameters,
        state: State,
        span: Span | Mapping[Model, Span],
        *,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Sample one transmission span in world coordinates.

        Args:
            params: Current physical parameters.
            state: Pose of the mechanism.
            span: Authored material span or chord. For a mixed batch supply a mapping from each model to its span.
            errors: Raise or return device status.

        Returns:
            Native positions in entrance order with shape (W, samples, 3), keyed by model for mixed worlds.
        """
        return self.query("route_geometry")(params, state, span, errors=errors)

    def transmission_coordinates(
        self, params: Parameters, state: State, *, errors: ErrorPolicy = "raise"
    ) -> Any:
        """Evaluate signed transmission coordinates in effort order.

        Args:
            params: Physical fields.
            state: Current configuration, velocity and actuator state.
            errors: Raise on failure or return device status.

        Returns:
            Native arrays in world order, optionally paired with diagnostics.
        """
        return self.query("transmission_coordinates")(params, state, errors=errors)

    def transmission_rates(
        self, params: Parameters, state: State, *, errors: ErrorPolicy = "raise"
    ) -> Any:
        """Evaluate transmission speeds in effort order.

        Args:
            params: Physical fields.
            state: Current configuration, velocity and actuator state.
            errors: Raise on failure or return device status.

        Returns:
            Native arrays in world order, optionally paired with diagnostics.
        """
        return self.query("transmission_rates")(params, state, errors=errors)

    def actuator_efforts(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Evaluate limited actuator efforts in transmission order.

        Args:
            params: Physical fields.
            state: Current configuration, velocity and actuator state.
            control: Commands, defaulting to zero.
            errors: Raise on failure or return device status.

        Returns:
            Native arrays in world order, optionally paired with diagnostics.
        """
        return self.query("actuator_efforts")(params, state, control, errors=errors)

    def actuation_force(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Evaluate the generalized actuator force.

        Args:
            params: Physical fields.
            state: Current configuration, velocity and actuator state.
            control: Commands, defaulting to zero.
            errors: Raise on failure or return device status.

        Returns:
            Native arrays in world order, optionally paired with diagnostics.
        """
        return self.query("actuation_force")(params, state, control, errors=errors)

    def state_derivative(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        external_force: Any = None,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Evaluate configuration, velocity and actuator rates.

        Args:
            params: Physical fields.
            state: Current configuration, velocity and actuator state.
            control: Commands, defaulting to zero.
            external_force: Additional generalized effort.
            errors: Raise on failure or return device status.

        Returns:
            Native arrays in world order, optionally paired with diagnostics.
        """
        return self.query("state_derivative")(
            params, state, control, external_force=external_force, errors=errors
        )

    def controller(
        self,
        tracker: feedback.ImpedanceTracker,
        *,
        state_map: Any = None,
        command_map: Any = None,
    ) -> feedback.Controller:
        """Bind a feedback law to the prepared plant.

        Args:
            tracker: Law for the plant or a nominal model.
            state_map: Optional measurement projection into nominal coordinates.
            command_map: Optional effort to plant command map.

        Returns:
            Controller with resolved model queries.
        """
        return feedback.Controller(self, tracker, state_map=state_map, command_map=command_map)

    def allocate_control(self) -> Control:
        """Allocate independent command storage.

        Returns:
            Full command rows in actuator order.
        """
        return self.control()

    def integrator(
        self,
        method: IntegrationMethod[SolverT],
        *,
        dt: float,
        projection_max_iterations: int = 8,
        projection_tolerance: float | None = None,
    ) -> SolverT:
        """Bind a time integration method.

        Args:
            method: Numerical specification implementing the binding protocol.
            dt: Fixed step duration or first adaptive trial in seconds.
            projection_max_iterations: Position correction budget per projection.
            projection_tolerance: Absolute position tolerance in each row's units.
                Defaults to the same precision dependent value as project_state.

        Returns:
            Integrator with step, rollout and resume operations.

        Raises:
            ValueError: The step size is nonpositive or nonfinite.
            UnsupportedQueryError: The method is unavailable on this runtime.
            TypeError: The bound object lacks a required operation.
        """
        self._check_live()
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if not isinstance(method, IntegrationMethod) or not callable(method.bind):
            raise UnsupportedQueryError(f"Unsupported integration method {method!r}")
        resolve_projection_tolerance(
            self.dtype, projection_max_iterations, projection_tolerance
        )
        solver = method.bind(self, dt=dt)
        if projection_max_iterations != 8 or projection_tolerance is not None:
            if not isinstance(solver, ConstrainedIntegrator):
                raise UnsupportedQueryError(
                    "This integrator does not support projection settings"
                )
            solver = replace(
                solver,
                projection_max_iterations=projection_max_iterations,
                projection_tolerance=projection_tolerance,
            )
        if not isinstance(solver, Integrator) or not all(
            callable(operation)
            for operation in (solver.step, solver.rollout, solver.resume)
        ):
            raise TypeError(
                "bind must return an integrator with step, rollout and resume"
            )
        return solver

    def allocate_state(self) -> State:
        """Allocate independent storage for a Warp step.

        Returns:
            State with the default initial values.
        """
        self._check_live()
        return defaults.state(self)

    def _apply_configuration_operation(
        self,
        q: _Array,
        operand: _Array,
        operation: Literal["rate", "retract", "difference"],
    ) -> _Array:
        """Validate and broadcast generalized coordinates for worlds sharing one model.

        Args:
            q: Initial stored coordinates with nq columns.
            operand: Generalized velocity or tangent displacement with nv columns,
                or a target configuration with nq columns for a difference.
            operation: Compute a coordinate rate, apply a displacement or recover it.

        Returns:
            One row per world. A rate contains nq coordinate derivatives,
            a retraction contains nq updated coordinates and a difference
            contains nv displacements in generalized velocity order.

        Raises:
            UnsupportedQueryError: If the worlds use different models.
            TypeError: If the backend or precision differs.
            ValueError: If placement, row count or coordinate width differs.
        """
        self._check_live()
        if len(self.groups) != 1:
            raise UnsupportedQueryError(
                "Configuration operations require all worlds to share one model"
            )
        model = self.models[0]
        num_coordinates = model.num_generalized_coordinates
        num_dofs = model.num_generalized_velocities
        operand_name = {"rate": "v", "retract": "displacement", "difference": "q_to"}[
            operation
        ]
        for name, values, width in (
            ("q_from" if operation == "difference" else "q", q, num_coordinates),
            (
                operand_name,
                operand,
                num_coordinates if operation == "difference" else num_dofs,
            ),
        ):
            self._ops.validate(self, values, name)
            if values.shape not in ((1, width), (self.num_worlds, width)):
                raise ValueError(
                    f"Expected {name} with one or {self.num_worlds} rows and {width} columns"
                )
        return self._ops.apply_configuration_operation(
            self._ops.broadcast(q, self.num_worlds),
            self._ops.broadcast(operand, self.num_worlds),
            operation,
            has_free_root=model.spec.root_joint.kind == "free",
        )

    def configuration_derivative(self, q: _Array, v: _Array) -> _Array:
        """Convert generalized velocities to rates of stored coordinates.

        Args:
            q: Stored generalized coordinates with shape (1, nq) or (W, nq).
            v: Generalized velocities with shape (1, nv) or (W, nv).

        Returns:
            Coordinate derivatives N(q) v with shape (W, nq). For a free root,
            the first four entries are quaternion derivatives in xyzw order.
        """
        return self._apply_configuration_operation(q, v, "rate")

    def retract_configuration(self, q: _Array, displacement: _Array) -> _Array:
        """Apply a tangent displacement to the generalized coordinates.

        Args:
            q: Initial stored coordinates with shape (1, nq) or (W, nq).
            displacement: Increments in generalized velocity order with shape
                (1, nv) or (W, nv). For a free root, supply a world rotation
                vector in radians followed by a translation in meters.

        Returns:
            Updated coordinates with shape (W, nq). A free root rotation
            increment left multiplies the orientation and preserves unit norm.
        """
        return self._apply_configuration_operation(q, displacement, "retract")

    def configuration_difference(self, q_from: _Array, q_to: _Array) -> _Array:
        """Recover the tangent displacement from one configuration to another.

        Args:
            q_from: Reference coordinates with shape (1, nq) or (W, nq).
            q_to: Target coordinates with shape (1, nq) or (W, nq).

        Returns:
            Displacements in generalized velocity order with shape (W, nv).
            A free root uses the shortest rotation in radians followed by
            the translation in meters. During JAX tracing or Warp graph capture,
            undefined rotations produce NaNs.

        Raises:
            ValueError: If an eager free root difference encounters a zero
                quaternion or an ambiguous rotation at the pi cut.
        """
        displacement = self._apply_configuration_operation(q_from, q_to, "difference")
        if self.models[0].spec.root_joint.kind == "free" and self._ops.can_read_on_host(
            displacement
        ):
            host = (
                displacement.numpy()
                if hasattr(displacement, "numpy")
                else np.asarray(displacement)
            )
            if not np.isfinite(host).all():
                raise ValueError(
                    "Undefined configuration difference at a zero quaternion or the pi cut"
                )
        return displacement
