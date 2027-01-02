"""Structural compatibility of model builds for grouped Warp execution."""

from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np

from ... import model as sm
from ..defaults import parameter_values


def entities(model: sm.Model) -> tuple:
    """List parameter owners in declaration order.

    Args:
        model: Bound layout.

    Returns:
        Entity owners including the model-wide field sentinel.
    """
    spec = model.spec
    members = (motion for joint in spec.joints for motion in joint.motions)
    return (None, *spec.links, *spec.joints, *members, *spec.inertias, *spec.actuators)


def varying_mounts(model: sm.Model) -> tuple[sm.Frame, ...]:
    """Find physical frames whose coordinates depend on the original world.

    Args:
        model: Built mechanism before partitioning or model replacement.

    Returns:
        Per-world link mounts, inertia attachments and closure endpoints.
    """
    frames = [edge.parent for edge in model.spec.connections]
    frames.extend(inertia.frame for inertia in model.spec.inertias)
    for closure in model.spec.closures:
        frames.extend((closure.first, closure.second))
    return tuple(
        frame
        for frame in frames
        if isinstance(frame.coordinate, tuple) and len(frame.coordinate) > 1
    )


def layout_signature(model: sm.Model) -> tuple:
    """Compare captured constants and distinguish them from editable fields.

    Args:
        model: Built mechanism.

    Returns:
        Ordered graph, attachment, actuation and spatial layout signature.
    """
    if model._layout_signature is not None:
        return model._layout_signature
    indices = {id(x): i for i, x in enumerate(entities(model)) if x is not None}

    defaults = parameter_values(model)
    editable = {
        (id(owner) if owner is not None else id(model.spec), name)
        for owner, name in defaults
    }
    for link in model.spec.links:
        if link.length is None:
            continue
        cross = link.cross_section
        for section in (
            cross.cross_sections
            if isinstance(cross, sm.CrossSectionProfile)
            else (cross,)
        ):
            # Hollow ellipse spline coefficients depend on the outer axes.
            if section.shape != "elliptical" or section.inner_dimensions is None:
                editable.add((id(section), "dimensions"))
            editable.add((id(section), "angle"))
        material = link.material
        for entry in (
            material.materials
            if isinstance(material, sm.MaterialProfile)
            else (material,)
        ):
            editable.update((id(entry), name) for name in entry.parameter_names)

    def freeze(value: Any, definition: bool = False) -> Any:
        """Replace ownership references by indices and omit device inputs.

        Args:
            value: Static graph record.
            definition: Expand the entity at its declaration site.

        Returns:
            A hashable description independent of object identities.
        """
        if not definition and id(value) in indices:
            return ("entity", indices[id(value)])
        if isinstance(value, tuple):
            return tuple(freeze(x) for x in value)
        if isinstance(value, np.ndarray):
            return value.shape, value.dtype, value.tobytes()
        if not is_dataclass(value):
            return value
        return type(value), tuple(
            (f.name, freeze(getattr(value, f.name)))
            for f in fields(value)
            if (id(value), f.name) not in editable
        )

    signature = (
        freeze(model.spec),
        tuple((name, x.shape) for (_, name), x in defaults.items()),
        tuple(freeze(x, True) for x in entities(model)),
        tuple(x.spatial_discretization for x in model.link_layouts),
    )
    # The structural key has exactly the lifetime of this immutable build.
    object.__setattr__(model, "_layout_signature", signature)
    return signature
