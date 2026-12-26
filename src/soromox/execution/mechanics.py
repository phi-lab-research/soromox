"""Shared structural checks and physical field order for mechanical queries."""

from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from typing import Any, Generic, TypeVar

import numpy as np

from .. import model as sm
from ..model.spatial_discretization import _COMPONENTS
from .arrays import Control, Parameters, State
from .queries import UnsupportedQueryError

_Array = TypeVar("_Array")


@dataclass(frozen=True, slots=True)
class DynamicsTerms(Generic[_Array]):
    """Group the four terms in the unconstrained manipulator equation.

    Each array has the runtime precision and device. The world axis W is
    local to one model. All forces are efforts conjugate to the nv velocity
    components, with the signs in ``M @ a + Cv + G + P = tau``. Warp can
    fill caller-owned arrays without replacing the container.

    Args:
        inertia_matrix: Generalized inertia M of shape ``(W, nv, nv)``.
        coriolis_force: Coriolis and centrifugal effort Cv of shape ``(W, nv)``.
        gravity_force: Gravity compensation G of shape ``(W, nv)``.
        passive_force: Elastic and damping compensation P of shape ``(W, nv)``.
    """

    inertia_matrix: _Array
    """Map generalized accelerations to inertial effort."""
    coriolis_force: _Array
    """Velocity dependent effort excluding damping and gravity."""
    gravity_force: _Array
    """Effort required to balance gravity."""
    passive_force: _Array
    """Effort required to balance passive elements."""


TERM_NAMES = tuple(field.name for field in dataclass_fields(DynamicsTerms))
KINEMATICS = ("forward_kinematics", "jacobian")
OPERATIONS = (
    *KINEMATICS,
    *TERM_NAMES,
    "forward_dynamics",
    "inverse_dynamics",
    "dynamics_terms",
)


def unsupported(model: sm.Model, name: str) -> str | None:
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
    if any(
        j.parent_xform != sm.Transform() or j.child_xform != sm.Transform()
        for j in spec.joints
    ):
        return "joint mount transforms"
    if name not in KINEMATICS and any(
        not isinstance(p, sm.JointImpedance) for p in spec.passive_elements
    ):
        return "unsupported passive element"
    if (
        len(spec.links) == 1
        and spec.root.length is not None
        and spec.root_joint.kind == "fixed"
    ):
        gvs = model.link_layouts[0].spatial_discretization
        section = spec.root.cross_section
        if gvs is None or gvs.cells != 1 or gvs.basis is None or gvs.basis.order != 0:
            return "requires one constant strain cell"
        if (
            not isinstance(section, sm.CrossSection)
            or section.shape != "rectangular"
            or section.inner_dimensions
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
            or spec.root.tip_transform.rotation != sm.Transform().rotation
        ):
            return "requires an elbow at the unrotated upper link tip"
        return None
    return "requires a fixed rectangular rod or two revolute bodies"


@dataclass(frozen=True)
class Site:
    """A rigid offset from a body, joint anchor or rod section.

    Args:
        depth: Active joint count or one for a moving rod section.
        fraction: Scale the coordinate by current rod length.
        coordinate: Scalar, vector or sample grid.
        transform: Offset from the moving frame.
    """

    depth: int
    """Number of moving ancestors, including this body."""
    fraction: bool
    """Whether the coordinate scales with the reference length."""
    coordinate: Any
    """Material abscissa in meters or a dimensionless fraction."""
    transform: sm.Transform
    """Rigid transform from the attachment frame to its moving reference."""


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
        Component indices or an empty tuple for the arm.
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
        keys.extend(
            (model, model.spec.root, key)
            for key in (
                "length",
                "density",
                "section_height",
                "section_width",
                "young_modulus",
                "poisson_ratio",
                "section_angle",
                "reference_strain",
            )
        )
    else:
        for joint in model.spec.joints:
            keys.extend(
                (model, joint, key)
                for key in ("axis", "rest", "stiffness", "damping", "armature")
            )
    for body, _ in bodies(model):
        keys.extend((model, body, key) for key in ("mass", "com", "inertia_com"))
    return keys


def coupling(model: sm.Model) -> np.ndarray:
    """Assemble physical spring preload, stiffness and damping in joint order.

    Args:
        model: Supported built mechanism.

    Returns:
        Rows containing preload and two dense coupling matrices.
    """
    n = model.num_generalized_velocities
    out = np.zeros((n, 1 + 2 * n))
    for element in model.spec.passive_elements:
        if isinstance(element, sm.JointImpedance):
            ids = np.array([model[j].layout.v.start for j in element.joints])
            out[ids, 0] += np.asarray(element.stiffness) @ element.rest
            out[np.ix_(ids, ids + 1)] += element.stiffness
            out[np.ix_(ids, ids + n + 1)] += element.damping
    return out


def inputs(
    run: Any,
    name: str,
    params: Parameters,
    state: State,
    argument: Any,
    target: Any,
    control: Control | None,
    tau: Any,
    acceleration: Any,
) -> tuple[Any, Any]:
    """Check operation inputs before dispatch.

    Args:
        run: Runtime owning the inputs.
        name: Operation name.
        params: Physical parameters.
        state: Current mechanical state.
        argument: Optional third positional argument to the query.
        target: Frame or per-model frames for kinematic queries.
        control: Optional zero-width commands.
        tau: Explicit applied generalized load.
        acceleration: Prescribed generalized acceleration for inverse dynamics.

    Returns:
        Validated frame target and external load or acceleration. A missing
        forward load denotes zero. Mixed Warp groups can supply a dictionary
        of native arrays with one or the local number of rows per model.

    Raises:
        TypeError: If an operand has the wrong type or precision.
        ValueError: If a shape or device does not match the runtime.
        UnsupportedQueryError: If a command requires actuator projection.
    """
    if not isinstance(params, Parameters) or not isinstance(state, State):
        raise TypeError("Expected Parameters and State")
    if argument is not None:
        if name in KINEMATICS and target is None:
            target = argument
        elif name == "inverse_dynamics" and acceleration is None:
            acceleration = argument
        elif name == "forward_dynamics" and control is None:
            control = argument
        else:
            raise TypeError(f"Duplicate or unexpected argument for {name}")
    if name in KINEMATICS and target is None:
        raise TypeError("Supply a target Frame")
    if name not in KINEMATICS and target is not None:
        raise TypeError("Unexpected target")
    if control is not None:
        if not isinstance(control, Control) or name != "forward_dynamics":
            raise TypeError("Control is only valid for forward_dynamics")
        if any(m.num_control_inputs for m in run.groups):
            raise UnsupportedQueryError(
                "Actuator projection is unavailable. Supply explicit generalized forces via tau"
            )
    if tau is not None and name != "forward_dynamics":
        raise TypeError("tau is only valid for forward_dynamics")
    if name == "inverse_dynamics" and acceleration is None:
        raise TypeError("inverse_dynamics requires acceleration")
    if name != "inverse_dynamics" and acceleration is not None:
        raise TypeError("acceleration is only valid for inverse_dynamics")
    field = "acceleration" if name == "inverse_dynamics" else "tau"
    vector = acceleration if name == "inverse_dynamics" else tau
    if vector is not None:
        grouped = isinstance(vector, dict)
        if grouped and (len(run.groups) == 1 or vector.keys() != run.groups.keys()):
            raise ValueError(f"Supply {field} for each distinct model")
        for model, ids in run.groups.items():
            value = vector[model] if grouped else vector
            run._ops.validate(run, value, field)
            count = len(ids) if grouped else run.num_worlds
            nv = model.num_generalized_velocities
            if value.shape not in ((1, nv), (count, nv)):
                raise ValueError(
                    f"Expected {field} with one or {count} rows and {nv} columns"
                )
    for data in (params, state):
        for (_, _owner, key), leaf in data._leaves.items():
            run._ops.validate(run, leaf, key)
    return target, vector
