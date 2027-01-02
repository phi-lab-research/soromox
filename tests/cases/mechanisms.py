"""SI inputs shared by the examples in #325 and future model builders."""

from dataclasses import dataclass

import numpy as np

import soromox.model as smx


class CosineBasis(smx.StrainBasis):
    """Provide one cosine mode per active component."""

    @property
    def num_modes(self) -> int:
        """Count available modes.

        Returns:
            One cosine mode.
        """
        return 1

    def sample(self, coordinates: np.ndarray) -> np.ndarray:
        """Evaluate the cosine mode.

        Args:
            coordinates: Local material coordinates.

        Returns:
            One value per grid point with a trailing mode axis.
        """
        return np.cos(coordinates[..., None])


@dataclass(frozen=True)
class Flexor:
    """Straight rectangular rod with a tendon at a fixed material offset."""

    length: float = 0.20
    height: float = 0.012
    width: float = 0.008
    density: float = 1050.0
    young_modulus: float = 2e6
    poisson_ratio: float = 0.45
    offset_y: float = 0.003
    time_constant: float = 0.02


@dataclass(frozen=True)
class MixedRod:
    """Two constant curvature cells, a hinge and a linear curvature field."""

    proximal: Flexor = Flexor()
    distal_length: float = 0.15
    distal_radius: float = 0.008
    distal_density: float = 1000.0
    distal_young_modulus: float = 1.5e6
    parent_x: float = 0.01
    parent_yaw: float = 0.3
    child_x: float = -0.005


@dataclass(frozen=True)
class Arm:
    """Straight links along +x, shoulder about +z and elbow about +y."""

    upper_length: float = 0.5
    upper_mass: float = 1.0
    upper_com: float = 0.25
    upper_inertia: tuple[float, ...] = (0.02, 0.03, 0.04)
    forearm_length: float = 0.4
    forearm_mass: float = 0.8
    forearm_com: float = 0.20
    forearm_inertia: tuple[float, ...] = (0.01, 0.02, 0.03)
    stiffness: tuple[float, float] = (0.5, 0.3)
    damping: tuple[float, float] = (0.02, 0.01)
    gravity: float = 9.81


def hinged_rod() -> smx.ModelSpec:
    """Assemble the mixed rod before choosing a strain basis.

    Returns:
        Two rods connected by a hinge with separate parent and child offsets.
    """

    case = MixedRod()
    rod = case.proximal
    proximal = smx.LinkSpec(
        "proximal",
        length=rod.length,
        density=rod.density,
        cross_section=smx.CrossSection.rectangular(height=rod.height, width=rod.width),
        reference_strain=(0, 0, 0, 1, 0, 0),
        material=smx.IsotropicMaterial(rod.young_modulus, rod.poisson_ratio),
    )
    distal = smx.LinkSpec(
        "distal",
        length=case.distal_length,
        density=case.distal_density,
        cross_section=smx.CrossSection.circular(radius=case.distal_radius),
        material=smx.IsotropicMaterial(case.distal_young_modulus, rod.poisson_ratio),
    )
    elbow = smx.JointSpec.revolute(
        "elbow",
        parent_xform=smx.Transform(
            xyz=(case.parent_x, 0, 0), rpy=(0, 0, case.parent_yaw)
        ),
        child_xform=smx.Transform(xyz=(case.child_x, 0, 0)),
        axis=(0, 0, 1),
    )
    return smx.ModelSpec(root=proximal).attach(distal, parent=proximal.tip, joint=elbow)


def compliant_arm() -> smx.ModelSpec:
    """Assign independent stiffness and damping to the shoulder and elbow.

    Returns:
        A two-link arm with prescribed body inertias and a revolute world mount.
    """

    case = Arm()
    upper = smx.LinkSpec(
        "upper",
        mass=case.upper_mass,
        com=(case.upper_com, 0, 0),
        inertia_com=smx.diagonal_inertia(*case.upper_inertia),
        tip=(case.upper_length, 0, 0),
    )
    forearm = smx.LinkSpec(
        "forearm",
        mass=case.forearm_mass,
        com=(case.forearm_com, 0, 0),
        inertia_com=smx.diagonal_inertia(*case.forearm_inertia),
        tip=(case.forearm_length, 0, 0),
    )
    shoulder = smx.JointSpec.revolute(
        "shoulder", axis=(0, 0, 1), stiffness=case.stiffness[0], damping=case.damping[0]
    )
    elbow = smx.JointSpec.revolute(
        "elbow", axis=(0, 1, 0), stiffness=case.stiffness[1], damping=case.damping[1]
    )
    return smx.ModelSpec(
        upper, root_joint=shoulder, gravity=(0, 0, -case.gravity)
    ).attach(forearm, parent=upper.tip, joint=elbow)


def rotary_stage() -> smx.ModelSpec:
    """Build a table with an eccentric turntable and a tool on its rim.

    Returns:
        Two rigid links with parallel vertical revolute axes spaced 0.2 m apart.
        The tip of the turntable marks a tool 0.1 m from its axis.
    """
    table = smx.LinkSpec(
        "table",
        mass=1.0,
        com=(0.0, 0.0, 0.0),
        inertia_com=smx.diagonal_inertia(0.02, 0.02, 0.04),
        tip=(0.0, 0.2, 0.0),
    )
    turntable = smx.LinkSpec(
        "turntable",
        mass=0.5,
        com=(0.0, 0.0, 0.0),
        inertia_com=smx.diagonal_inertia(0.002, 0.002, 0.004),
        tip=(0.1, 0.0, 0.0),
    )
    spin = smx.JointSpec.revolute("spin", axis=(0, 0, 1))
    index = smx.JointSpec.revolute("index", axis=(0, 0, 1))
    return smx.ModelSpec(table, root_joint=spin).attach(
        turntable, parent=table.tip, joint=index
    )


def filtered_flexor() -> smx.ModelSpec:
    """Equip the rectangular reference rod with one filtered tendon.

    Returns:
        Physical graph with a fixed root and one continuous tension state.
    """
    case = Flexor()
    link = hinged_rod().root
    offset = (case.offset_y, 0.0)
    span = smx.Span(
        link.frame(fraction=0, offset_yz=offset),
        link.frame(fraction=1, offset_yz=offset),
        routing=smx.routing.PrescribedPath.linear(intercept_yz=offset),
    )
    drive = smx.ActuatorSpec(
        "flexor",
        transmission=smx.Tendon(span),
        model=smx.DirectEffort(),
        command_filter=smx.FirstOrderFilter(time_constant=case.time_constant),
    )
    return smx.ModelSpec(link, actuators=(drive,))


def serial_model(intervals: int = 3) -> smx.Model:
    """Build an eight coordinate mixed chain.

    Args:
        intervals: Integration intervals on the variable strain link.

    Returns:
        Two constant cells, a mounted hinge, four Legendre coordinates
        and a slide carrying a rigid tool.
    """
    spec = hinged_rod()
    proximal, distal = spec.links
    tool = smx.LinkSpec(
        "tool",
        mass=0.12,
        com=(0.015, 0, 0),
        inertia_com=smx.diagonal_inertia(0.0001, 0.0002, 0.0002),
        tip=(0.03, 0, 0),
    )
    slide = smx.JointSpec.prismatic("slide", axis=(1, 0, 0), armature=0.01)
    return spec.attach(tool, parent=distal.tip, joint=slide).build(
        spatial_discretization={
            proximal: smx.GVS.legendre(
                order=0, cells=2, strain_components=("kappa_z",)
            ),
            distal: smx.GVS.legendre(
                order=1,
                strain_components=("kappa_y", "kappa_z"),
                quadrature=smx.GaussLegendre(points=4, intervals=intervals),
            ),
        }
    )


def floating_rod_with_payload() -> smx.Model:
    """Build a free rod with an offset inertia at a fixed material distance.

    Returns:
        A rod whose attachment can change cells when the length changes.
    """
    link = filtered_flexor().root
    spec = smx.ModelSpec(link, root_joint=smx.JointSpec.free()).with_inertias(
        smx.InertiaSpec(
            "plate",
            link.frame(s=0.09),
            mass=0.035,
            com=(0.01, 0.02, 0.0),
            inertia_com=smx.diagonal_inertia(1e-5, 2e-5, 2e-5),
        )
    )
    return spec.build(
        spatial_discretization=smx.GVS.legendre(
            order=2, cells=2, strain_components=("kappa_y", "kappa_z")
        )
    )


def uniform_rod(
    name: str, length: float, *, strain_plane: str | None = None
) -> smx.LinkSpec:
    """Describe a uniform rod.

    Args:
        name: Unique link identifier.
        length: Reference length in meters.
        strain_plane: Restrict strains to the xy plane when set to "xy".

    Returns:
        Physical link.
    """
    return smx.LinkSpec(
        name,
        length=length,
        strain_plane=strain_plane,
        density=1000.0,
        cross_section=smx.CrossSection.circular(radius=0.01),
        material=smx.IsotropicMaterial(1.0e6, 0.3),
    )


def rod_with_rigid_spacer() -> smx.Model:
    """Build two deformable links separated by a rigid cylinder.

    Returns:
        Serial model with two active bending coordinates.
    """
    a, b, c = (
        uniform_rod("base", 0.2),
        uniform_rod("spacer", 0.1),
        uniform_rod("tip", 0.1),
    )
    spec = smx.ModelSpec(a).attach(b, parent=a.tip).attach(c, parent=b.tip)
    bend = smx.GVS.legendre(order=0, strain_components=("kappa_y",))
    return spec.build(spatial_discretization={a: bend, b: smx.GVS.rigid(), c: bend})


def bending_rod(
    *, rolling: bool, plane: str | None = "xy", order: int = 0, points: int = 5
) -> smx.Model:
    """Build the same bending rod with planar or full spatial transport.

    Args:
        rolling: Allow rotation about the longitudinal axis at the base.
        plane: Local strain plane, or None for spatial transport.
        order: Legendre degree for the bending strain.
        points: Quadrature points per interval.

    Returns:
        Rod model with a fixed or rolling base.
    """
    link = smx.LinkSpec(
        "bend",
        length=0.15,
        density=1000.0,
        material=smx.IsotropicMaterial(2.0e6, 0.45),
        cross_section=smx.CrossSection.circular(radius=0.01),
        strain_plane=plane,
    )
    joint = (
        smx.JointSpec.revolute("roll", axis=(1, 0, 0))
        if rolling
        else smx.JointSpec.fixed()
    )
    spec = smx.ModelSpec(link, root_joint=joint)
    return spec.build(
        spatial_discretization=smx.GVS.legendre(
            order=order,
            strain_components=("kappa_z",),
            quadrature=smx.GaussLegendre(points=points),
        )
    )


def hinged_tree(*, reverse: bool = False) -> smx.Model:
    """Build a planar Y with three independent hinge angles.

    Args:
        reverse: Declare the shorter child first to permute the local coordinates.

    Returns:
        A rotating trunk with two independently moving rigid links at its tip.
    """
    bodies = [
        smx.LinkSpec(
            name,
            mass=mass,
            com=(length / 2, 0, 0),
            inertia_com=smx.diagonal_inertia(inertia, inertia, inertia),
            tip=(length, 0, 0),
        )
        for name, length, mass, inertia in (
            ("trunk", 1.0, 2.0, 0.2),
            ("left", 0.8, 1.5, 0.1),
            ("right", 0.6, 1.0, 0.05),
        )
    ]
    trunk, left, right = bodies
    spec = smx.ModelSpec(
        trunk,
        gravity=(0, -9.81, 0),
        root_joint=smx.JointSpec.revolute("base", axis=(0, 0, 1)),
    )
    for link in (right, left) if reverse else (left, right):
        spec = spec.attach(
            link,
            parent=trunk.tip,
            joint=smx.JointSpec.revolute(link.name + "_hinge", axis=(0, 0, 1)),
        )
    return spec.build()


def mixed_tree(*, fraction: float | tuple[float, ...] = 0.75) -> smx.Model:
    """Attach two different branches to the same material frame.

    Args:
        fraction: Fork location along the trunk, shared or specified per world.

    Returns:
        A variable strain trunk with a flexible child and a hinged rigid tool.
    """
    trunk = uniform_rod("trunk", 0.24)
    finger = uniform_rod("finger", 0.12)
    tool = smx.LinkSpec(
        "tool",
        mass=0.08,
        com=(0.03, 0, 0),
        tip=(0.06, 0, 0),
        inertia_com=smx.diagonal_inertia(2e-5, 4e-5, 4e-5),
    )
    fork = trunk.frame(fraction=fraction)
    left = smx.JointSpec.fixed(parent_xform=smx.Transform(rpy=(0, 0, 0.4)))
    right = smx.JointSpec.revolute(
        "hinge", axis=(0, 0, 1), parent_xform=smx.Transform(rpy=(0, 0, -0.5))
    )
    spec = smx.ModelSpec(trunk, gravity=(0, -9.81, 0))
    spec = spec.attach(finger, parent=fork, joint=left)
    spec = spec.attach(tool, parent=fork, joint=right)
    return spec.build(
        spatial_discretization={
            trunk: smx.GVS.legendre(order=1, strain_components=("kappa_z",)),
            finger: smx.GVS.legendre(order=0, strain_components=("kappa_z",)),
        }
    )


def mixed_rod_tree() -> smx.Model:
    """Mount rigid and deformable rods and an interior inertia on a flexible trunk.

    Returns:
        A tree with quadrature rows on both sides of a rigid aggregate.
    """
    trunk = uniform_rod("trunk", 0.24)
    spacer = uniform_rod("spacer", 0.05)
    branch = uniform_rod("branch", 0.12)
    plate = smx.InertiaSpec(
        "plate",
        trunk.frame(fraction=0.6),
        mass=0.035,
        com=(0.01, 0.02, 0.0),
        inertia_com=smx.diagonal_inertia(1e-5, 2e-5, 2e-5),
    )
    spec = smx.ModelSpec(trunk, gravity=(0, -9.81, 0)).with_inertias(plate)
    spec = spec.attach(spacer, parent=trunk.tip)
    spec = spec.attach(branch, parent=trunk.tip)
    return spec.build(
        spatial_discretization={
            trunk: smx.GVS.legendre(order=1, strain_components=("kappa_z",)),
            spacer: smx.GVS.rigid(),
            branch: smx.GVS.legendre(order=0, strain_components=("kappa_z",)),
        }
    )
