"""Model factories with explicit SI inputs and no numerical dependencies."""

from collections.abc import Sequence

from .graph import ModelSpec
from .specs import JointSpec, LinkSpec, diagonal_inertia


def pendulum(*, lengths: Sequence[float], masses: Sequence[float]) -> ModelSpec:
    """Build a chain of uniform slender rods with vertical gravity.

    Args:
        lengths: Rod lengths in meters.
        masses: Rod masses in kilograms, in the same order.

    Returns:
        Planar pendulum with angles measured from the positive x axis.

    Raises:
        ValueError: For empty, mismatched or nonpositive inputs.
    """
    if not len(lengths) or len(lengths) != len(masses):
        raise ValueError("Supply a mass for every pendulum link")
    for index, (length, mass) in enumerate(zip(lengths, masses, strict=True)):
        if length <= 0 or mass <= 0:
            raise ValueError("Pendulum lengths and masses must be positive")
        moment = mass * length**2 / 12
        link = LinkSpec(
            f"rod_{index}",
            mass=mass,
            com=(length / 2, 0, 0),
            inertia_com=diagonal_inertia(0, moment, moment),
            tip=(length, 0, 0),
        )
        joint = JointSpec.revolute(f"pivot_{index}", axis=(0, 0, 1))
        if index == 0:
            spec = ModelSpec(link, root_joint=joint, gravity=(0, -9.81, 0))
        else:
            spec = spec.attach(link, parent=spec.links[-1].tip, joint=joint)
    return spec
