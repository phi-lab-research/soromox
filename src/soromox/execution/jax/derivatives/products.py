"""Compose JAX linearizations with the differentiated matrix solve."""

import jax
import jax.numpy as jnp

from ...derivatives import InputCotangents, Linearization, inputs
from ...queries import UnsupportedQueryError
from ..math.linear_algebra import solve_policy

zeros_like = jnp.zeros_like


def check(binding):
    """Check rule coverage.

    Args:
        binding: Requested derivative policy.
    """
    if binding.derivative_mode == "analytic":
        raise UnsupportedQueryError(
            f"{binding.name}: no complete analytic rule for {binding.modes}"
        )


def linearize(binding, values, active):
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

    def operation(*xs):
        return binding.operation(**(values | unpack(xs)), errors="return")

    token = solve_policy.set(binding.derivative_mode)
    try:
        value, push, status = jax.linearize(operation, *arrays, has_aux=True)
    finally:
        solve_policy.reset(token)
    status.raise_if_failed()

    def pull(seed):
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
