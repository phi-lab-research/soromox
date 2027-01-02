"""Typed references to physical inputs without numerical backend storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, overload

from .actuation.actuator_models import CustomActuatorModel
from .actuation.transmissions import Chamber, FixedRatioTransmission
from .cross_sections import CrossSectionProfile
from .materials import MaterialProfile
from .selection import _validate
from .specs import JointSpec
from .views import Actuator, Entity, Handle, Inertia, Link

if TYPE_CHECKING:
    from .model import Model


@dataclass(frozen=True, slots=True)
class ModelParameters:
    """Index the physical inputs of one model through `model.parameters`.

    Args:
        owner: Model that will supply parameter values at execution.
    """

    owner: Model
    """Build defining the eligible entities."""

    def __getitem__(self, key: Handle | tuple[Handle, ...]) -> ParameterSelection:
        """Bind a single entity or an ordered tuple to this model.

        Args:
            key: Original specifications or views from this build.

        Returns:
            A typed field selection. A tuple retains its entity axis.

        Raises:
            TypeError: If the entities have different kinds or invalid types.
            ValueError: If any handle is foreign, missing or repeated.
        """
        handles = key if isinstance(key, tuple) else (key,)
        return ParameterSelection(
            tuple(self.owner._view(handle) for handle in handles),
            isinstance(key, tuple),
        )


class _Field:
    """Bind a declared physical field by its public attribute name."""

    def __set_name__(self, owner: type, name: str) -> None:
        """Record the name once when the class is defined.

        Args:
            owner: Class declaring this field.
            name: Attribute used to request the field.
        """
        self.name = name

    def __set__(self, selection: ParameterSelection, value: object) -> None:
        """Keep the descriptor read-only even on raw descriptor access.

        Args:
            selection: Target selection.
            value: Attempted replacement.

        Raises:
            AttributeError: Parameter references are immutable.
        """
        raise AttributeError(f"{self.name} is read-only")

    @overload
    def __get__(self, selection: None, owner: type) -> _Field: ...

    @overload
    def __get__(self, selection: ParameterSelection, owner: type) -> ParameterRef: ...

    def __get__(
        self, selection: ParameterSelection | None, owner: type
    ) -> ParameterRef | _Field:
        """Check the requested field against the selected physical inputs.

        Args:
            selection: Entities bound through model.parameters.
            owner: Class declaring the attribute.

        Returns:
            A hashable reference with the resolved field shape.
        """
        if selection is None:
            return self
        return ParameterRef(selection, self.name)


@dataclass(frozen=True, slots=True)
class ParameterSelection:
    """Select compatible physical fields on a group of entities.

    Args:
        entities: Ordered views of one kind from the same model.
        keep_entity_axis: Keep the entity dimension for a tuple, even of size one.

    Raises:
        TypeError: If the selection mixes entity kinds.
        ValueError: If a target is missing, repeated or belongs to another build.
    """

    entities: tuple[Entity, ...]
    """Selected link, joint, actuator or inertia views."""
    keep_entity_axis: bool
    """Whether the caller supplied a tuple."""

    length = _Field()
    """Rod reference length [m]."""
    density = _Field()
    """Volumetric density [kg/m³]."""
    reference_strain = _Field()
    """Reference curvature and linear strain, shape (6,)."""
    young_modulus = _Field()
    """Isotropic Young's modulus [Pa]."""
    viscosity = _Field()
    """Isotropic viscosity [Pa·s]."""
    shear_modulus = _Field()
    """Independent shear modulus [Pa]."""
    poisson_ratio = _Field()
    """Poisson's ratio."""
    cross_section_radius = _Field()
    """Circular outer radius [m]."""
    cross_section_height = _Field()
    """Rectangular height along y [m]."""
    cross_section_width = _Field()
    """Rectangular width along z [m]."""
    cross_section_semi_major = _Field()
    """First elliptical semiaxis [m]."""
    cross_section_semi_minor = _Field()
    """Second elliptical semiaxis [m]."""
    cross_section_angle = _Field()
    """Orientation of the cross section [rad]."""
    mass = _Field()
    """Prescribed body or attached mass [kg]."""
    com = _Field()
    """Center of mass in local axes [m], shape (3,)."""
    inertia_com = _Field()
    """Inertia about the center of mass [kg m²], shape (3, 3)."""
    axis = _Field()
    """Unit joint axis, shape (3,)."""
    pitch = _Field()
    """Screw displacement per radian [m/rad]."""
    rest = _Field()
    """Scalar joint rest coordinate [rad or m]."""
    stiffness = _Field()
    """Scalar joint stiffness or 6 × 6 sectional stiffness."""
    damping = _Field()
    """Scalar joint damping or 6 × 6 sectional damping."""
    armature = _Field()
    """Scalar joint armature [kg m² or kg]."""
    time_constant = _Field()
    """Command filter time constant [s]."""
    gear = _Field()
    """Gear ratio of a single joint transmission."""
    area = _Field()
    """Effective chamber area [m²]."""

    def __post_init__(self) -> None:
        """Require a well-defined entity axis and unique, compatible handles."""
        entities = tuple(self.entities)
        if not all(isinstance(item, Entity) for item in entities):
            raise TypeError("Parameter targets must be model views")
        _validate(entities)
        if not all(type(item.spec) is type(entities[0].spec) for item in entities):
            raise TypeError("Parameter targets must have the same entity kind")
        if len({item.spec for item in entities}) != len(entities):
            raise ValueError("Duplicate parameter target")
        if not self.keep_entity_axis and len(entities) != 1:
            raise ValueError("Only one parameter target can omit the entity axis")
        object.__setattr__(self, "entities", entities)

    def custom_parameter(self, name: str) -> ParameterRef:
        """Select a declared parameter of a custom actuator model.

        Args:
            name: Field name within the actuator model.

        Returns:
            A reference preserving the declared vector width, even for width one.

        Raises:
            ValueError: If the schemas, units or widths do not agree.
        """
        return ParameterRef(self, name, is_custom=True)


def _field_shape(entity: Entity, name: str) -> tuple[int, ...]:
    """Resolve a built-in field against its physical source.

    Args:
        entity: One owned handle.
        name: Selected field.

    Returns:
        Shape without world or entity axes, including any profile knot axis.

    Raises:
        ValueError: If the parameter is absent or derived.
    """
    if isinstance(entity, Inertia) or (
        isinstance(entity, Link) and entity.length is None
    ):
        shapes = {"mass": (), "com": (3,), "inertia_com": (3, 3)}
        if name in shapes:
            return shapes[name]
    elif isinstance(entity, Link):
        material = entity.spec.material
        if material is not None and name in material.parameter_names:
            prefix = (
                (len(material.knots),) if isinstance(material, MaterialProfile) else ()
            )
            return (*prefix, 6, 6) if name in ("stiffness", "damping") else prefix
        if name in ("length", "density"):
            return ()
        if name == "reference_strain":
            return (6,)
        cross_section = entity.spec.cross_section
        shape: tuple[int, ...] = ()
        if isinstance(cross_section, CrossSectionProfile):
            shape = (len(cross_section.knots),)
            cross_section = cross_section.cross_sections[0]
        dimensions = {
            "circular": ("cross_section_radius",),
            "rectangular": ("cross_section_height", "cross_section_width"),
            "elliptical": ("cross_section_semi_major", "cross_section_semi_minor"),
        }
        if cross_section is not None and (
            name == "cross_section_angle" or name in dimensions[cross_section.shape]
        ):
            return shape
    elif isinstance(entity.spec, JointSpec):
        if entity.spec.axis is not None:
            if name == "axis":
                return (3,)
            if name in ("rest", "stiffness", "damping", "armature"):
                return ()
            if name == "pitch" and entity.spec.pitch is not None:
                return ()
    elif isinstance(entity, Actuator):
        if name == "time_constant" and entity.spec.command_filter is not None:
            return ()
        if len(entity.spec.transmissions) == 1:
            target = entity.spec.transmissions[0]
            if (
                name == "gear"
                and isinstance(target, FixedRatioTransmission)
                and len(target.coordinates) == 1
            ) or (name == "area" and isinstance(target, Chamber)):
                return ()
    raise ValueError(f"Parameter {name!r} is unavailable on {entity.spec.name!r}")


def _custom_parameter_schema(entity: Entity, name: str) -> tuple[str, str, str, int]:
    """Identify a parameter in a custom actuator schema.

    Args:
        entity: Candidate actuator.
        name: Component field name.

    Returns:
        Component name, version, unit and width.

    Raises:
        ValueError: If the actuator does not declare this field.
    """
    if isinstance(entity, Actuator) and isinstance(
        entity.spec.model, CustomActuatorModel
    ):
        actuator_model = entity.spec.model
        for entry in actuator_model.parameters:
            if entry.name == name:
                return (
                    actuator_model.name,
                    actuator_model.version,
                    entry.unit,
                    len(entry.values),
                )
    raise ValueError(f"Unknown custom parameter {name!r} on {entity.spec.name!r}")


@dataclass(frozen=True, slots=True)
class ParameterRef:
    """Identify one physical input across ordered targets in a single build.

    Args:
        selection: Model views and entity axis convention.
        name: Physical field or custom actuator parameter.
        is_custom: Resolve a custom actuator parameter in its own namespace.

    Raises:
        ValueError: If a target lacks the field or its shape is incompatible.
    """

    selection: ParameterSelection
    """Ordered model entities defining this input."""
    name: str
    """Name of the physical input."""
    is_custom: bool = False
    """Whether the field belongs to a custom actuator model."""
    shape: tuple[int, ...] = field(init=False)
    """Logical dimensions following the world axis."""

    def __post_init__(self) -> None:
        """Determine the common field shape before numerical storage exists."""
        entities = self.selection.entities
        shape: tuple[int, ...]
        if self.is_custom:
            schemas = {_custom_parameter_schema(item, self.name) for item in entities}
            if len(schemas) != 1:
                raise ValueError(
                    f"Incompatible custom parameter schemas for {self.name!r}"
                )
            shape = (schemas.pop()[-1],)
        else:
            shapes = {_field_shape(item, self.name) for item in entities}
            if len(shapes) != 1:
                raise ValueError(f"Incompatible shapes for {self.name!r}")
            shape = shapes.pop()
        if self.selection.keep_entity_axis:
            shape = (len(entities), *shape)
        object.__setattr__(self, "shape", shape)

    @property
    def owner(self) -> Model:
        """Identify the build defining this parameter.

        Returns:
            The model shared by every target in this reference.
        """
        return self.selection.entities[0].owner
