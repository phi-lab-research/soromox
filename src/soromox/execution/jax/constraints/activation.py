"""Differentiate impulses at successive unilateral constraint activations."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array


def differentiate_activations(
    accumulate_impulses: Callable[..., tuple], *inputs: Array
) -> tuple:
    """Differentiate accumulated impulses without storing a fixed event tape.

    Args:
        accumulate_impulses: Dynamic loop returning integrated and total impulses, flags and codes.
        *inputs: Row gaps, relative motion, response matrix and step durations.
            Each input has one leading entry per world.

    Returns:
        Integrated and total impulses and the two diagnostic fields.
    """
    integrate = jax.custom_jvp(accumulate_impulses)

    @integrate.defjvp
    def differentiate(primals: tuple, tangents: tuple) -> tuple:
        """Expose a transposable linear map for the dynamic event sequence.

        Args:
            primals: Initial inputs in constraint space.
            tangents: Perturbations of the inputs.

        Returns:
            Primal result and the directional change in both impulse fields.
        """

        def perturbed(offsets: tuple) -> tuple:
            """Apply the same independent perturbation to each world.

            Args:
                offsets: One perturbation for each input without its world axis.

            Returns:
                Differentiable outputs and the full primal result.
            """
            result = accumulate_impulses(
                *(x + dx for x, dx in zip(primals, offsets, strict=True))
            )
            return result[:2], result

        # Forward differentiation supports a dynamic while loop. Sharing seeds
        # across independent worlds avoids a quadratic batch of cross-world zeros.
        zeros = tuple(jnp.zeros_like(x[0]) for x in primals)
        blocks, result = jax.jacfwd(perturbed, has_aux=True)(zeros)

        def product(row: tuple) -> Array:
            """Contract one output's sensitivity blocks with the input tangents.

            Args:
                row: Per-world derivatives of a single impulse field.

            Returns:
                Directional derivative in row order.
            """
            worlds, rows = row[0].shape[:2]
            return sum(
                jnp.einsum(
                    "wri,wi->wr",
                    block.reshape(worlds, rows, -1),
                    dx.reshape(worlds, -1),
                )
                for block, dx in zip(row, tangents, strict=True)
            )

        return result, (*map(product, blocks), *map(jnp.zeros_like, result[2:]))

    return integrate(*inputs)
