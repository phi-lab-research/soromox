"""Build array defaults from physical specifications without importing a backend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .. import model as sm
from .arrays import Control, Parameters, State

if TYPE_CHECKING:
    from .runtime import ModelRuntime


def parameters(run: ModelRuntime) -> Parameters:
    """Load one shared row per physical input.

    Args:
        run: Owning runtime.

    Returns:
        Parameters with separate leaves for editable columns.
    """
    leaves = {}
    for model in run.groups:

        def add(entity, name, value, model=model):
            leaves[model, entity, name] = run._ops.array(run, np.asarray(value)[None])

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
                add(item, field, getattr(item.material, field))
            section = item.cross_section
            assert section is not None
            profile = isinstance(section, sm.CrossSectionProfile)
            sections = (
                section.cross_sections
                if isinstance(section, sm.CrossSectionProfile)
                else (section,)
            )
            fields = {
                "rectangular": ("height", "width"),
                "circular": ("radius",),
                "elliptical": ("semi_major", "semi_minor"),
            }[sections[0].shape]
            for i, name in enumerate((*fields, "angle")):
                values = [
                    s.angle if name == "angle" else s.dimensions[i] for s in sections
                ]
                add(item, "section_" + name, values if profile else values[0])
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
    return Parameters(run, leaves)


def state(run: ModelRuntime) -> State:
    """Expand default initial conditions into independent rows.

    Args:
        run: Owning runtime.

    Returns:
        Full configurations, velocities and physical actuator states.
    """
    leaves = {}
    for model, ids in run.groups.items():
        q = np.zeros((len(ids), model.num_generalized_coordinates))
        v = np.zeros((len(ids), model.num_generalized_velocities))
        z = np.zeros((len(ids), model.num_actuator_states))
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
        for field, value in (("q", q), ("v", v), ("actuator_state", z)):
            leaves[model, None, field] = run._ops.array(run, value)
    return State(run, leaves)


def control(run: ModelRuntime) -> Control:
    """Allocate command defaults independently per actuator.

    Args:
        run: Owning runtime.

    Returns:
        Zero controls, including an explicit empty array for passive mechanisms.
    """
    leaves = {}
    for model, ids in run.groups.items():
        for drive in model.spec.actuators or (None,):
            width = drive.num_control_inputs if drive else 0
            leaves[model, drive, "u"] = run._ops.array(run, np.zeros((len(ids), width)))
    return Control(run, leaves)
