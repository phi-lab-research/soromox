"""Translate GVS strain parameterizations to kernel-independent Warp operands."""

import jax.numpy as jnp

from soromox.execution.warp.gvs.operands import GVSStrainOperands
from soromox.systems.gvs.strain_parameterization import (
    FixedBasisStrainParameterization,
    GaussianPulseStrainParameterization,
    SigmoidStrainParameterization,
    SumStrainParameterization,
)
from soromox.systems.gvs.strain_parameterization.fixed_basis import COMPONENTS


def supports_strain_parameterization(field) -> bool:
    """Whether a public field has a native device representation.

    Args:
        field: Strain parameterization with static coordinate layout and numeric leaves.

    Returns:
        True for built-in parameterizations with a native Warp representation.
    """

    if type(field) is SumStrainParameterization:
        return all(
            supports_strain_parameterization(child) for child in field.parameterizations
        )
    return type(field) in (
        FixedBasisStrainParameterization,
        SigmoidStrainParameterization,
        GaussianPulseStrainParameterization,
    )


def strain_operands(model):
    """Pack supported strain functions in the native executor's coordinate order.

    Args:
        model: GVS model with resolved segment layout and quadrature.

    Returns:
        Padded term descriptors and weights for native Warp evaluation.
    """
    families = ("monomial", "legendre", "chebyshev", "fourier", "gaussian", "imq")

    def lower(field, offset=0):
        """Flat list of native scalar term descriptors for the parameterization subtree.

        Args:
            field: Strain parameterization with static coordinate layout and numeric
                leaves.
            offset: Starting coordinate index in the packed internal configuration.

        Returns:
            Flat list of native scalar term descriptors for the parameterization
            subtree.
        """
        terms = []
        if type(field) is SumStrainParameterization:
            for child in field.parameterizations:
                terms.extend(lower(child, offset))
                offset += child.num_coordinates
            return terms
        if type(field) not in (
            FixedBasisStrainParameterization,
            SigmoidStrainParameterization,
            GaussianPulseStrainParameterization,
        ):
            raise NotImplementedError(
                f"Native Warp has no strain adapter for {type(field).__name__}."
            )
        for i, component in enumerate(field.components):
            weight = jnp.eye(6, dtype=model.segment_lengths.dtype)[
                COMPONENTS.index(component)
            ]
            if type(field) is FixedBasisStrainParameterization:
                for slot in range(field.widths[i]):
                    terms.append(
                        (
                            1,
                            (offset, 0, 0),
                            (families.index(field.family), field.order[i], slot),
                            weight,
                        )
                    )
                    offset += 1
            else:
                terms.append(
                    (
                        2 if type(field) is SigmoidStrainParameterization else 3,
                        (offset, offset + 1, offset + 2),
                        (0, 0, 0),
                        weight,
                    )
                )
                offset += 3
        return terms

    segments = []
    for segment in model.params.segments:
        field = segment.strain_parameterization
        terms = lower(field)
        if type(field) is FixedBasisStrainParameterization:
            terms = [
                (kind, (field.column_order[coords[0]], 0, 0), basis, weights)
                for kind, coords, basis, weights in terms
            ]
        segments.append(terms)
    width = max(1, *(len(x) for x in segments))
    kinds, coordinates, basis, weights = [], [], [], []
    for terms in segments:
        terms += [
            (
                0,
                (0, 0, 0),
                (0, 0, 0),
                jnp.zeros(6, dtype=model.segment_lengths.dtype),
            )
        ] * (width - len(terms))
        kinds.append([t[0] for t in terms])
        coordinates.append([t[1] for t in terms])
        basis.append([t[2] for t in terms])
        weights.append(jnp.stack([t[3] for t in terms]))
    return GVSStrainOperands(
        jnp.asarray(kinds, dtype=jnp.int32),
        jnp.asarray(coordinates, dtype=jnp.int32),
        jnp.asarray(basis, dtype=jnp.int32),
        jnp.stack(weights),
        model.integration_points[:, :-1],
        model.scale_rotational_basis_by_length,
    )
