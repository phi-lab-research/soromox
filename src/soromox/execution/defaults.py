"""Build array defaults from physical specifications without importing a backend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .. import model as sm
from .arrays import Control, Parameters, State

if TYPE_CHECKING:
    from ..model import Model
    from .runtime import ModelRuntime


def parameters(
    runtime: ModelRuntime, *, models: tuple[Model, ...] | None = None
) -> Parameters:
    """Load one shared row per physical input.

    Args:
        runtime: Owning runtime.
        models: Optional subset requiring fresh storage.

    Returns:
        Parameters with separate leaves for editable columns.
    """
    return Parameters(
        runtime,
        {
            (model, entity, name): runtime._ops.array(runtime, value[None])
            for model in (runtime.groups if models is None else models)
            for (entity, name), value in parameter_values(model).items()
        },
    )


def parameter_values(model: sm.Model) -> dict[tuple, np.ndarray]:
    """Resolve editable parameters before device upload.

    Args:
        model: Physical model with bound parameter owners.

    Returns:
        Numeric defaults by entity and field, excluding the world axis.
    """
    leaves = {}

    def add(entity: object, name: str, value: object) -> None:
        """Register one physical input.

        Args:
            entity: Physical owner or None for gravity.
            name: Device field.
            value: Shared default.

        Returns:
            None. Adds the field to the layout.
        """
        leaves[entity, name] = np.asarray(value)

    spec = model.spec
    add(None, "gravity", spec.gravity)
    for item in (*spec.links, *spec.inertias):
        if not isinstance(item, sm.LinkSpec) or item.length is None:
            for field in ("mass", "com", "inertia_com"):
                add(item, field, getattr(item, field))
            continue
        for field in ("length", "density", "reference_strain"):
            add(item, field, getattr(item, field))
        for field in ("young_modulus", "poisson_ratio"):
            add(
                item,
                field,
                [getattr(m, field) for m in item.material.materials]
                if isinstance(item.material, sm.MaterialProfile)
                else getattr(item.material, field),
            )
        cross_section = item.cross_section
        assert cross_section is not None
        is_profile = isinstance(cross_section, sm.CrossSectionProfile)
        cross_sections = (
            cross_section.cross_sections
            if isinstance(cross_section, sm.CrossSectionProfile)
            else (cross_section,)
        )
        fields = {
            "rectangular": ("height", "width"),
            "circular": ("radius",),
            "elliptical": ("semi_major", "semi_minor"),
        }[cross_sections[0].shape]
        for i, name in enumerate((*fields, "angle")):
            values = [
                s.angle if name == "angle" else s.dimensions[i] for s in cross_sections
            ]
            add(item, "cross_section_" + name, values if is_profile else values[0])
    for joint in spec.joints:
        if joint.axis is not None:
            for name in (
                "axis",
                "pitch",
                "stiffness",
                "damping",
                "armature",
                "rest",
            ):
                value = getattr(joint, name)
                if value is not None:
                    add(joint, name, value)
    for drive in spec.actuators:
        if drive.command_filter:
            add(drive, "time_constant", drive.command_filter.time_constant)
        if len(drive.transmissions) == 1:
            target = drive.transmissions[0]
            if isinstance(target, sm.JointEffort):
                add(drive, "gear", target.gear)
            if isinstance(target, sm.Chamber):
                add(drive, "area", target.area)
        for parameter in getattr(drive.model, "parameters", ()):
            add(drive, "custom:" + parameter.name, parameter.values)
    return leaves


def state(runtime: ModelRuntime, *, models: tuple[Model, ...] | None = None) -> State:
    """Expand default initial conditions into independent rows.

    Args:
        runtime: Owning runtime.
        models: Optional subset requiring fresh storage.

    Returns:
        Full configurations, velocities and physical actuator states.
    """
    leaves = {}
    for model in runtime.groups if models is None else models:
        world_ids = runtime.groups[model]
        q = np.zeros((len(world_ids), model.num_generalized_coordinates))
        v = np.zeros((len(world_ids), model.num_generalized_velocities))
        z = np.zeros((len(world_ids), model.num_actuator_states))
        for layout in model.joint_layouts:
            joint = layout.joint
            if joint.kind == "free":
                q[:, layout.q.start + 3] = 1
            elif joint.kind == "compound":
                q[:, layout.q] = [motion.initial_position for motion in joint.motions]
                v[:, layout.v] = [motion.initial_velocity for motion in joint.motions]
            elif joint.axis is not None:
                q[:, layout.q] = joint.initial_position
                v[:, layout.v] = joint.initial_velocity
        for drive in model.spec.actuators:
            values = []
            if drive.command_filter:
                values.extend(
                    [drive.command_filter.initial_value] * drive.num_control_inputs
                )
            for field in getattr(drive.model, "state", ()):
                values.extend(field.values)
            z[:, model[drive].actuator_state] = values
        leaves[model, None, "time"] = runtime._ops.array(
            runtime, np.zeros((len(world_ids), 1))
        )
        for field, value in (("q", q), ("v", v), ("actuator_state", z)):
            leaves[model, None, field] = runtime._ops.array(runtime, value)
    return State(runtime, leaves)


def control(
    runtime: ModelRuntime, *, models: tuple[Model, ...] | None = None
) -> Control:
    """Allocate command defaults independently per actuator.

    Args:
        runtime: Owning runtime.
        models: Optional subset requiring fresh storage.

    Returns:
        Zero controls, including an explicit empty array for passive mechanisms.
    """
    leaves = {}
    for model in runtime.groups if models is None else models:
        world_ids = runtime.groups[model]
        for drive in model.spec.actuators or (None,):
            width = drive.num_control_inputs if drive else 0
            leaves[model, drive, "u"] = runtime._ops.array(
                runtime, np.zeros((len(world_ids), width))
            )
    return Control(runtime, leaves)
