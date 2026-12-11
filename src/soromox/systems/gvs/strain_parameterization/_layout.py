"""Static layout validation and lowering metadata, without numeric copies."""

import jax
from jax import Array

from .fixed_basis import FixedBasisStrainParameterization


def coordinate_order(parameterization):
    """Execution columns in public order; general fields already use public order.

    Args:
        parameterization: Executable strain-increment parameterization.

    Returns:
        Public-to-execution coordinate permutation; general fields keep public order.
    """
    if type(parameterization) is FixedBasisStrainParameterization:
        return parameterization.column_order
    return tuple(range(parameterization.num_coordinates))


def parameterization_layout(parameterization):
    """PyTree structure and array signatures, safe with traced numeric leaves.

    Args:
        parameterization: Executable strain-increment parameterization.

    Returns:
        Hashable static layout identifying the parameterization and coordinate
        structure.
    """
    leaves, tree = jax.tree.flatten(parameterization)
    if any(not isinstance(leaf, (Array, jax.core.Tracer)) for leaf in leaves):
        raise TypeError(
            "Numeric parameterization parameters must be array leaves; mark layout choices static."
        )
    return tree, tuple((leaf.shape, leaf.dtype) for leaf in leaves)
