"""Static layout validation and lowering metadata, without numeric copies."""

import jax
from jax import Array

from .fixed_basis import FixedBasisStrainParameterization


def coordinate_order(parameterization):
    """Execution columns in public order; general fields already use public order."""
    if type(parameterization) is FixedBasisStrainParameterization:
        return parameterization.column_order
    return tuple(range(parameterization.num_coordinates))


def parameterization_layout(parameterization):
    """PyTree structure and array signatures, safe with traced numeric leaves."""
    leaves, tree = jax.tree.flatten(parameterization)
    if any(not isinstance(leaf, (Array, jax.core.Tracer)) for leaf in leaves):
        raise TypeError(
            "Numeric parameterization parameters must be array leaves; mark layout choices static."
        )
    return tree, tuple((leaf.shape, leaf.dtype) for leaf in leaves)
