"""Backend-independent models with resolved spatial coordinates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast, overload

from .. import execution
from .actuation.actuators import ActuatorSpec
from .actuation.transmissions import FixedRatioTransmission
from .constraints import CoordinateConstraint
from .layout import JointLayout, LinkLayout, resolve_impedance_indices, resolve_layout
from .parameter_refs import ModelParameters
from .selection import ActuatorSelection, Chain, CoordinateSelection
from .spatial_discretization import GVS
from .specs import Coordinate, InertiaSpec, JointSpec, LinkSpec
from .views import Actuator, CoordinateView, Entity, Handle, Inertia, Joint, Link, _Spec

if TYPE_CHECKING:
    from jax.sharding import Mesh

    from .actuation.passive import CoordinateImpedance
    from .graph import ModelSpec


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False, init=False)
class Model:
    """Represent a physical mechanism with a fixed spatial discretization.

    Build with ModelSpec.build. Each build has a distinct identity,
    including builds sharing the same immutable graph or quadrature grids.
    """

    spec: ModelSpec
    """Original physical graph, including closures and attached masses."""
    link_layouts: tuple[LinkLayout, ...]
    """Link coordinates and grids in depth-first order, root first."""
    joint_layouts: tuple[JointLayout, ...]
    """Incoming joint coordinates in the same order as their child links."""

    _layout_signature: tuple | None = field(init=False, repr=False)
    _indices: dict[_Spec, int] = field(repr=False)
    _scalar_joint_layouts: dict[JointSpec, JointLayout] = field(repr=False)
    _impedance_indices: dict[CoordinateImpedance, tuple[int, ...]] = field(repr=False)
    _command_slices: tuple[slice, ...] = field(repr=False)
    _state_slices: tuple[slice, ...] = field(repr=False)

    def __init__(
        self,
        spec: ModelSpec,
        *,
        spatial_discretization: GVS | Mapping[LinkSpec, GVS] | None = None,
    ) -> None:
        """Resolve the model on the host.

        Args:
            spec: Validated physical mechanism.
            spatial_discretization: Shared GVS or one choice per rod. Omit
                for a mechanism consisting entirely of prescribed bodies.

        Raises:
            TypeError: If a spatial discretization has the wrong type.
            ValueError: If strain support, coordinate targets or integration rules are invalid.
        """
        object.__setattr__(self, "_layout_signature", None)
        object.__setattr__(self, "spec", spec)
        links, joints = resolve_layout(spec, spatial_discretization)
        object.__setattr__(self, "link_layouts", links)
        object.__setattr__(self, "joint_layouts", joints)
        object.__setattr__(
            self,
            "_scalar_joint_layouts",
            {
                motion.joint: motion
                for layout in joints
                for motion in layout.scalar_motions
            },
        )

        object.__setattr__(
            self,
            "_impedance_indices",
            resolve_impedance_indices(spec, links, self._scalar_joint_layouts),
        )

        # Link and joint declaration order can differ from traversal order.
        indices: dict[_Spec, int] = {layout.link: i for i, layout in enumerate(links)}
        indices.update((layout.joint, i) for i, layout in enumerate(joints))
        indices.update((part, i) for i, part in enumerate(spec.inertias))
        commands = []
        states = []
        nu = memory = 0
        for i, drive in enumerate(spec.actuators):
            indices[drive] = i
            next_u = nu + drive.num_control_inputs
            next_state = memory + drive.num_actuator_states
            commands.append(slice(nu, next_u))
            states.append(slice(memory, next_state))
            nu, memory = next_u, next_state
        object.__setattr__(self, "_indices", indices)
        object.__setattr__(self, "_command_slices", tuple(commands))
        object.__setattr__(self, "_state_slices", tuple(states))

        # A strain selector is only resolvable after choosing the basis.
        for drive in spec.actuators:
            for target in drive.transmissions:
                if isinstance(target, FixedRatioTransmission):
                    for coordinate in target.coordinates:
                        self[coordinate]
        for constraint in spec.constraints:
            if isinstance(constraint, CoordinateConstraint):
                self[constraint.coordinate]

    def prepare(
        self,
        *,
        backend: str,
        num_worlds: int = 1,
        device: str | Mesh | None = None,
        dtype: str = "float32",
        num_threads: int | None = None,
        forward_dynamics_solver: str = "dense",
        max_concurrent_loads: int | None = None,
    ) -> execution.ModelRuntime:
        """Bind identical model layouts to a numerical backend.

        Args:
            backend: Explicit backend, jax or warp.
            num_worlds: Number of independent instances.
            device: Device name or a local JAX mesh with one world axis.
            dtype: Floating point precision, float32 or float64.
            num_threads: Maximum CPU workers for Warp mechanics. Defaults to the
                available CPUs, capped by world count. One runs inline. Leave
                unset on JAX and CUDA.
            forward_dynamics_solver: Use "dense" for Cholesky or "recursive" for
                direct elimination of joint and strain coordinates.
            max_concurrent_loads: Maximum number of constraint loads Warp solves at
                once per world. Defaults to one on CPU and all loads on CUDA.

        Returns:
            A runtime for dispatching queries on the selected device.
        """
        if type(num_worlds) is not int or num_worlds < 1:
            raise ValueError("num_worlds must be a positive integer")
        return execution.ModelRuntime.from_models(
            (self,) * num_worlds,
            backend=backend,
            device=device,
            dtype=dtype,
            num_threads=num_threads,
            forward_dynamics_solver=forward_dynamics_solver,
            max_concurrent_loads=max_concurrent_loads,
        )

    @property
    def num_generalized_coordinates(self) -> int:
        """Count configuration entries per world.

        Returns:
            Width of q, including four quaternion entries for a free root.
        """
        return self.link_layouts[-1].q.stop

    @property
    def num_generalized_velocities(self) -> int:
        """Count independent velocity entries before applying loop constraints.

        Returns:
            Width of v, including three angular velocities for a free root.
        """
        return self.link_layouts[-1].v.stop

    @property
    def num_control_inputs(self) -> int:
        """Count command entries per world.

        Returns:
            Combined input width in actuator declaration order.
        """
        return self._command_slices[-1].stop if self._command_slices else 0

    @property
    def num_actuator_states(self) -> int:
        """Count physical memory entries per world.

        Returns:
            Continuous and discrete actuator state width, counting shared fields once.
        """
        return self._state_slices[-1].stop if self._state_slices else 0

    @property
    def num_efforts(self) -> int:
        """Count transmitted efforts per world.

        Returns:
            Number of scalar drive outputs before projection to generalized loads.
        """
        return sum(drive.num_efforts for drive in self.spec.actuators)

    @property
    def parameters(self) -> ModelParameters:
        """Identify physical inputs before choosing a backend.

        Returns:
            A model-specific index of parameter fields, independent of world count.
        """
        return ModelParameters(self)

    def incoming_joint(self, link: LinkSpec | Link) -> Joint:
        """Find the joint immediately before a link.

        Args:
            link: Physical link or its view in this model.

        Returns:
            The incoming joint, including the world mount for the root.

        Raises:
            TypeError: If the handle is not a link.
            ValueError: If the link is outside this model.
        """
        view = self._view(link)
        if not isinstance(view, Link):
            raise TypeError("Expected a link")
        return Joint(self, self.joint_layouts[view.index].joint)

    def _view(self, handle: Handle) -> Entity:
        """Resolve one handle without interpreting it as a path.

        Args:
            handle: Physical specification or previously resolved view.

        Returns:
            The corresponding view in this build.

        Raises:
            TypeError: If the handle has no model view.
            ValueError: If the handle is foreign.
        """
        if isinstance(handle, Entity):
            if handle.owner is not self:
                raise ValueError("Handle belongs to another model build")
            return handle
        if isinstance(handle, Coordinate):
            return CoordinateView(self, handle)
        if isinstance(handle, LinkSpec):
            return Link(self, handle)
        if isinstance(handle, JointSpec):
            return Joint(self, handle)
        if isinstance(handle, ActuatorSpec):
            return Actuator(self, handle)
        if isinstance(handle, InertiaSpec):
            return Inertia(self, handle)
        raise TypeError(
            "Expected a link, joint, coordinate, actuator or attached inertia"
        )

    @overload
    def __getitem__(self, key: Coordinate | CoordinateView) -> CoordinateView: ...

    @overload
    def __getitem__(self, key: LinkSpec | Link) -> Link: ...

    @overload
    def __getitem__(self, key: JointSpec | Joint) -> Joint: ...

    @overload
    def __getitem__(self, key: ActuatorSpec | Actuator) -> Actuator: ...

    @overload
    def __getitem__(self, key: InertiaSpec | Inertia) -> Inertia: ...

    @overload
    def __getitem__(self, key: slice | Chain) -> Chain: ...

    @overload
    def __getitem__(
        self, key: tuple[ActuatorSpec | Actuator, ...] | ActuatorSelection
    ) -> ActuatorSelection: ...

    @overload
    def __getitem__(
        self,
        key: tuple[
            LinkSpec
            | JointSpec
            | Link
            | Joint
            | Coordinate
            | CoordinateView
            | slice
            | CoordinateSelection,
            ...,
        ]
        | CoordinateSelection,
    ) -> CoordinateSelection: ...

    def __getitem__(
        self, key: Handle | slice | tuple | CoordinateSelection | ActuatorSelection
    ) -> Entity | CoordinateSelection | ActuatorSelection:
        """Resolve a handle, inclusive chain or ordered tuple of handles.

        Args:
            key: One physical handle or view, an inclusive slice, a tuple of
                mechanical handles and paths, or a tuple of actuators.

        Returns:
            A model view, a Chain or an ordered selection with source column maps.

        Raises:
            TypeError: If a handle or combination has no applicable selection.
            ValueError: If a handle is foreign or repeated, or the path is invalid.
        """
        if isinstance(key, (CoordinateSelection, ActuatorSelection)):
            if key.owner is not self:
                raise ValueError("Selection belongs to another model build")
            return key
        if isinstance(key, slice):
            if key.start is None or key.stop is None or key.step is not None:
                raise ValueError("A chain needs both endpoints and no stride")
            start = self._view(key.start)
            end = self._view(key.stop)
            if not isinstance(start, (Link, Joint)) or not isinstance(
                end, (Link, Joint)
            ):
                raise TypeError("Chain endpoints must be links or joints")
            return Chain(start, end)
        if not isinstance(key, tuple):
            return self._view(key)

        items: list[Entity] = []
        for part in key:
            if isinstance(part, (slice, CoordinateSelection, ActuatorSelection)):
                items.extend(self[part].items)
            else:
                items.append(self._view(part))
        # The selection constructors validate every item after path expansion.
        if items and isinstance(items[0], Actuator):
            return ActuatorSelection(cast(tuple[Actuator, ...], tuple(items)))
        return CoordinateSelection(
            cast(tuple[Link | Joint | CoordinateView, ...], tuple(items))
        )
