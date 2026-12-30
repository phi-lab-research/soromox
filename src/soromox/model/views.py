"""Read-only handles for one spatially discretized model."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar

from numpy.typing import ArrayLike

from .actuation.actuators import ActuatorSpec
from .frames import Frame, FrameBinding, _FrameOwner
from .layout import JointLayout, LinkLayout, strain_offset
from .specs import Coordinate, InertiaSpec, JointSpec, LinkSpec

if TYPE_CHECKING:
    from .model import Model

_Spec = LinkSpec | JointSpec | ActuatorSpec | InertiaSpec


@dataclass(frozen=True, slots=True)
class _View:
    """Identify an entity by its model build and source specification."""

    owner: Model = field(repr=False)
    """Model that resolved this handle."""
    spec: _Spec
    """Original physical specification."""
    _spec_type: ClassVar[type]

    def __post_init__(self) -> None:
        """Reject mismatched kinds and handles from outside the graph."""
        if not isinstance(self.spec, self._spec_type):
            raise TypeError(f"Expected a {self._spec_type.__name__}")
        if self.spec not in self.owner._indices:
            raise ValueError(f"{self.spec.name!r} is outside this model")

    @property
    def index(self) -> int:
        """Locate the entity in its model.

        Returns:
            Traversal index for links and joints, declaration index otherwise.
        """
        return self.owner._indices[self.spec]


@dataclass(frozen=True, slots=True)
class Link(_View, _FrameOwner):
    """View one link and its strain coordinates through `model[link]`.

    Args:
        owner: Model containing the link.
        spec: Physical link of this model.
    """

    spec: LinkSpec
    """Original link specification."""
    _spec_type = LinkSpec
    _frame_bindings = LinkSpec._frame_bindings

    @property
    def layout(self) -> LinkLayout:
        """Look up the resolved strain space.

        Returns:
            The link's configuration and velocity slices, basis and quadrature.
        """
        return self.owner.link_layouts[self.index]

    @property
    def length(self) -> float | None:
        """Read the reference length for material frame validation.

        Returns:
            Nominal length in meters, or None for a prescribed body.
        """
        return self.spec.length

    @property
    def base(self) -> Frame:
        """Locate the entrance of this link.

        Returns:
            A frame bound to the link in this build.
        """
        return Frame(self, FrameBinding.BASE)

    @property
    def tip(self) -> Frame:
        """Locate the exit of this link.

        Returns:
            A frame bound to the link in this build.
        """
        return Frame(self, FrameBinding.TIP)

    def frame(
        self,
        *,
        s: ArrayLike | None = None,
        fraction: ArrayLike | None = None,
        offset_yz: tuple[float, float] = (0.0, 0.0),
    ) -> Frame:
        """Select a material point or samples in this build.

        Args:
            s: Reference abscissa [m], scalar, (W,) or (W, S).
            fraction: Reference length fraction instead of s, with the same shapes.
            offset_yz: Transverse offset in material axes [m].

        Returns:
            A frame retaining the model identity and sampling coordinates.

        Raises:
            ValueError: If the link or coordinates do not define material points.
        """
        return replace(
            self.spec.frame(s=s, fraction=fraction, offset_yz=offset_yz), owner=self
        )


@dataclass(frozen=True, slots=True)
class Joint(_View, _FrameOwner):
    """View an incoming joint, including every motion of a compound joint.

    Args:
        owner: Model containing the joint.
        spec: Primary joint or root mount of this model.
    """

    spec: JointSpec
    """Original joint specification."""
    _spec_type = JointSpec
    _frame_bindings = JointSpec._frame_bindings

    @property
    def layout(self) -> JointLayout:
        """Look up the resolved joint coordinates.

        Returns:
            The joint's configuration and velocity slices.
        """
        return self.owner.joint_layouts[self.index]

    @property
    def parent_anchor(self) -> Frame:
        """Locate the joint on the parent side.

        Returns:
            A frame preceding the joint motion in this build.
        """
        return Frame(self, FrameBinding.PARENT_ANCHOR)

    @property
    def child_anchor(self) -> Frame:
        """Locate the joint on the child side.

        Returns:
            A frame following the joint motion in this build.
        """
        return Frame(self, FrameBinding.CHILD_ANCHOR)


@dataclass(frozen=True, slots=True)
class Actuator(_View):
    """View the input and physical state of a declared drive.

    Args:
        owner: Model containing the actuator.
        spec: Actuator in the model's declaration order.
    """

    spec: ActuatorSpec
    """Original actuator specification."""
    _spec_type = ActuatorSpec

    @property
    def u(self) -> slice:
        """Locate the commands for this drive.

        Returns:
            Input columns in the declared channel order.
        """
        return self.owner._command_slices[self.index]

    @property
    def effort(self) -> slice:
        """Locate output channels independently of commands and memory.

        Returns:
            Effort columns in transmission order.
        """
        start = sum(
            drive.num_efforts for drive in self.owner.spec.actuators[: self.index]
        )
        return slice(start, start + self.spec.num_efforts)

    @property
    def actuator_state(self) -> slice:
        """Locate the memory for this drive.

        Returns:
            Physical actuator state columns, empty for a memoryless law.
        """
        return self.owner._state_slices[self.index]


@dataclass(frozen=True, slots=True)
class Inertia(_View):
    """View a concentrated mass attached to the model.

    Args:
        owner: Model carrying the inertia.
        spec: Inertia attached to a link or joint.
    """

    spec: InertiaSpec
    """Original inertia specification."""
    _spec_type = InertiaSpec

    @property
    def frame(self) -> Frame:
        """Resolve the mass attachment against the owning model.

        Returns:
            The original mounting frame with its link or joint bound to this build.
        """
        frame = self.spec.frame
        assert isinstance(frame.owner, (LinkSpec, JointSpec))
        return replace(frame, owner=self.owner[frame.owner])


@dataclass(frozen=True, slots=True)
class CoordinateView:
    """Bind a scalar joint motion or strain coefficient to a model.

    Args:
        owner: Model providing the coordinate slices.
        coordinate: Selector on a joint or rod in this model.
    """

    owner: Model = field(repr=False)
    """Build defining the state layout."""
    coordinate: Coordinate
    """Scalar selector with its original physical owner."""
    q: slice = field(init=False, compare=False)
    """Position column in the stored configuration."""
    v: slice = field(init=False, compare=False)
    """Velocity column, also used for tangent configurations."""

    def __post_init__(self) -> None:
        """Validate ownership and resolve the selected scalar slices."""
        source = self.owner[self.coordinate.owner]
        if isinstance(source, Joint):
            layout = self.owner._scalar_joint_layouts[
                self.coordinate.motion or source.spec
            ]
            q, v = layout.q, layout.v
        else:
            link = source.layout
            offset = strain_offset(link, self.coordinate)
            start_q, start_v = link.q.start + offset, link.v.start + offset
            q, v = slice(start_q, start_q + 1), slice(start_v, start_v + 1)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "v", v)

    @property
    def spec(self) -> JointSpec | LinkSpec:
        """Identify the physical source.

        Returns:
            Scalar motion or link owning the selected coefficient.
        """
        return self.coordinate.motion or self.coordinate.owner


Entity = Link | Joint | Actuator | Inertia | CoordinateView
Handle = _Spec | Coordinate | Entity
