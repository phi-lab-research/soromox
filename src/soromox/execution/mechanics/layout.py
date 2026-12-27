"""Resolve physical fields, moving frames and joint coupling for both backends."""

from itertools import accumulate

import numpy as np

from ... import model as sm
from ...model.spatial_discretization import _COMPONENTS
from ..queries import UnsupportedQueryError
from .types import Site

# Each field occupies this many scalar columns in a world row. Derive both
# the packing order and the numerical offsets from these ordered mappings.
_ROD = {
    "length": 1,
    "density": 1,
    "cross_section_height": 1,
    "cross_section_width": 1,
    "young_modulus": 1,
    "poisson_ratio": 1,
    "cross_section_angle": 1,
    "reference_strain": 6,
}
_JOINT = {"axis": 3, "rest": 1, "stiffness": 1, "damping": 1, "armature": 1}
_BODY = {"mass": 1, "com": 3, "inertia_com": 9}

GRAVITY_WIDTH = 3
(
    LENGTH,
    DENSITY,
    CROSS_SECTION_HEIGHT,
    CROSS_SECTION_WIDTH,
    YOUNG_MODULUS,
    POISSON_RATIO,
    CROSS_SECTION_ANGLE,
    REFERENCE_STRAIN,
    ROD_END,
) = accumulate(_ROD.values(), initial=GRAVITY_WIDTH)
AXIS, REST, STIFFNESS, DAMPING, ARMATURE, JOINT_WIDTH = accumulate(
    _JOINT.values(), initial=0
)
MASS, COM, INERTIA_COM, BODY_WIDTH = accumulate(_BODY.values(), initial=0)
FIRST_JOINT = GRAVITY_WIDTH
SECOND_JOINT = FIRST_JOINT + JOINT_WIDTH
JOINTS_END = SECOND_JOINT + JOINT_WIDTH


def site(model: sm.Model, frame: sm.Frame) -> Site:
    """Reduce a public frame to its moving reference and fixed offset.

    Args:
        model: Frame owner.
        frame: Target attachment.

    Returns:
        Resolved frame description.

    Raises:
        TypeError: If the target is not a frame.
        UnsupportedQueryError: If the frame needs chord geometry.
    """
    if not isinstance(frame, sm.Frame):
        raise TypeError("Supply a target Frame")
    binding = frame.binding
    local = frame.local_transform
    if binding == sm.FrameBinding.WORLD:
        return Site(0, False, 0.0, local)
    assert frame.owner is not None
    handle = model[frame.owner]
    if binding == sm.FrameBinding.CHORD:
        raise UnsupportedQueryError("USD chord binding requires simulation geometry")
    if isinstance(handle, sm.Joint):
        if handle.spec.kind == "fixed":
            return Site(0, False, 0.0, local)
        if binding == sm.FrameBinding.PARENT_ANCHOR:
            if handle.index:
                assert model.spec.root.tip_transform is not None
                local = model.spec.root.tip_transform @ local
            return Site(handle.index, False, 0.0, local)
        return Site(handle.index + 1, False, 0.0, local)
    if handle.spec.length is None:
        if binding == sm.FrameBinding.TIP:
            assert handle.spec.tip_transform is not None
            local = handle.spec.tip_transform @ local
        return Site(handle.index + 1, False, 0.0, local)
    coord = frame.coordinate
    if coord is None:
        coord = float(binding == sm.FrameBinding.TIP)
    return Site(1, binding != sm.FrameBinding.ABSCISSA, coord, local)


def components(model: sm.Model) -> tuple[int, ...]:
    """Locate active strain coordinates.

    Args:
        model: Supported build.

    Returns:
        Component indices or an empty tuple for a rigid serial chain.
    """
    gvs = model.link_layouts[0].spatial_discretization
    return (
        tuple(_COMPONENTS.index(name) for name in gvs.basis.strain_components)
        if gvs and gvs.basis is not None
        else ()
    )


def bodies(model: sm.Model) -> list:
    """Enumerate discrete inertias once in physical parameter order.

    Args:
        model: Supported build.

    Returns:
        Pairs of mass owner and resolved mount.
    """
    return [
        (link, site(model, link.base))
        for link in model.spec.links
        if link.length is None
    ] + [(obj, site(model, obj.frame)) for obj in model.spec.inertias]


def fields(model: sm.Model) -> list:
    """Order physical operands independently of source storage sharing.

    Args:
        model: Supported build.

    Returns:
        Storage keys for gravity, geometry, material, joints and bodies.
    """
    keys: list[tuple] = [(model, None, "gravity")]
    if components(model):
        keys.extend((model, model.spec.root, key) for key in _ROD)
    else:
        for joint in model.spec.joints:
            keys.extend((model, joint, key) for key in _JOINT)
    for body, _ in bodies(model):
        keys.extend((model, body, key) for key in _BODY)
    return keys


def coupling(model: sm.Model) -> np.ndarray:
    """Assemble physical spring preload, stiffness and damping in joint order.

    Args:
        model: Supported built mechanism.

    Returns:
        Rows containing preload and two dense coupling matrices.
    """
    num_dofs = model.num_generalized_velocities
    out = np.zeros((num_dofs, 1 + 2 * num_dofs))
    for element in model.spec.passive_elements:
        if isinstance(element, sm.JointImpedance):
            velocity_indices = np.array(
                [model[j].layout.v.start for j in element.joints]
            )
            out[velocity_indices, 0] += np.asarray(element.stiffness) @ element.rest
            out[np.ix_(velocity_indices, velocity_indices + 1)] += element.stiffness
            out[np.ix_(velocity_indices, velocity_indices + num_dofs + 1)] += (
                element.damping
            )
    return out
