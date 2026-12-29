"""Compose JAX linearizations with the differentiated matrix solve."""

from typing import Any

import jax
import jax.numpy as jnp

from ...derivatives import DifferentiableQuery, InputCotangents, Linearization, inputs
from ...queries import UnsupportedQueryError
from ...status import Status
from ..constraints import recording_derivatives
from ..math.linear_algebra import solve_policy

zeros_like = jnp.zeros_like


def add_offset(value: jax.Array, direction: jax.Array, scale: float) -> jax.Array:
    """Select a neighboring evaluation point.

    Args:
        value: Primal storage.
        direction: Input direction.
        scale: Signed magnitude.

    Returns:
        The array at the displaced point.
    """
    return value + scale * direction


def interval_slope(lower: jax.Array, upper: jax.Array, radius: float) -> jax.Array:
    """Compute the derivative of a uniform interval average.

    Args:
        lower: Output at the lower endpoint.
        upper: Output at the upper endpoint.
        radius: Half the interval width.

    Returns:
        Derivative with respect to the interval center.
    """
    return (upper - lower) * (0.5 / radius)


def check(binding: DifferentiableQuery) -> None:
    """Check rule coverage.

    Args:
        binding: Requested derivative policy.

    Returns:
        None. Check coverage before tracing the operation.

    Raises:
        UnsupportedQueryError: If complete analytical rules are required.
    """
    if binding.derivative_mode == "analytic":
        raise UnsupportedQueryError(
            f"{binding.name}: no complete analytic rule for {binding.modes}"
        )


def linearize(
    binding: DifferentiableQuery, values: dict[str, Any], active: dict[str, Any]
) -> tuple[Any, Linearization]:
    """Record the forward map once and transpose it for reverse products.

    Args:
        binding: Bound operation.
        values: Bound primal arguments.
        active: Differentiable operands.

    Returns:
        Primal output and reusable derivative products.
    """
    selected, pack, unpack = inputs(binding, active)
    arrays = tuple(selected.values())

    def operation(*xs: jax.Array) -> tuple[Any, Status]:
        """Evaluate the query with the selected leaves as tracing inputs.

        Args:
            *xs: Active arrays in storage order.

        Returns:
            Primal result and auxiliary status excluded from differentiation.
        """
        return binding.operation(**(values | unpack(xs)), errors="return")

    recording = recording_derivatives.set(True)
    token = solve_policy.set(binding.derivative_mode)
    try:
        value, push, status = jax.linearize(operation, *arrays, has_aux=True)
    finally:
        solve_policy.reset(token)
        recording_derivatives.reset(recording)
    status.raise_if_failed()

    def pull(seed: Any) -> InputCotangents:
        """Transpose the recorded map at the supplied output cotangent.

        Args:
            seed: JAX pytree matching the result structure and leaf shapes.

        Returns:
            Gradients in input order with broadcast rows reduced.

        Raises:
            ValueError: If the tree structure or leaf shapes differ.
        """
        if jax.tree.structure(value) != jax.tree.structure(seed):
            raise ValueError("Cotangent structure mismatch")
        for x, y in zip(jax.tree.leaves(value), jax.tree.leaves(seed), strict=True):
            binding.runtime._ops.validate(binding.runtime, y, "cotangent")
            if x.shape != y.shape:
                raise ValueError("Cotangent shape mismatch")
        gradients = jax.linear_transpose(push, *arrays)(seed)
        return InputCotangents(**unpack(gradients, gradients=True))

    return value, Linearization(
        binding.modes, lambda directions: push(*pack(directions)), pull
    )
