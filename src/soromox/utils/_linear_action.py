"""Batch-aware linear actions with scalar and column implementations.

The scalar action maps direction vectors to one output vector. The column
implementation evaluates the same map on several directions while sharing
preparation at a fixed residual point. A transpose primitive preserves this
choice when reverse-mode Jacobians batch output cotangents.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.extend import core
from jax.interpreters import ad, batching, mlir


@dataclass(frozen=True)
class _LinearActionSpec:
    """Static specification of linear-action kernels and their residual PyTree.

    Attributes:
        scalar: Vector implementation of the map.
        columns: Column implementation of the same map.
        scalar_transpose: Optional vector implementation of the transposed map.
        tree: Residual PyTree structure.
        mask: Whether each residual leaf is a dynamic array.
        static: Non-array residual leaves in flattening order.
        input_sizes: Row counts of the direction inputs.
        output_size: Row count of the result.
    """

    scalar: Callable
    columns: Callable
    scalar_transpose: Callable | None
    tree: jax.tree_util.PyTreeDef
    mask: tuple[bool, ...]
    static: tuple[Any, ...]
    input_sizes: tuple[int, ...]
    output_size: int

    @property
    def residual_count(self):
        """Count the dynamic residual operands.

        Returns:
            Number of array leaves passed to the primitive.
        """
        return sum(self.mask)

    def residuals(self, arrays):
        """Reconstruct the residual PyTree.

        Args:
            arrays: Dynamic residual leaves in flattening order.

        Returns:
            Residual PyTree combining array operands and static metadata.
        """
        dynamic, static = iter(arrays), iter(self.static)
        return jax.tree.unflatten(
            self.tree,
            [next(dynamic) if active else next(static) for active in self.mask],
        )


def linear_action(
    scalar, columns, residuals, directions, output_size, *, scalar_transpose=None
):
    """Apply a linear map, sharing preparation across batched directions.

    Args:
        scalar: Callable ``(residuals, *vectors) -> vector``.
        columns: Callable ``(residuals, *matrices) -> matrix`` representing the
            same linear map. Every matrix column is an independent direction.
        residuals: Fixed model/state data as a PyTree of arrays and static values.
        directions: Tuple of direction matrices, each shape ``(input_size, k)``.
            All matrices have the same column count and floating-point dtype;
            the map must return that dtype.
        output_size: Number of components of the output vector.
        scalar_transpose: Optional callable ``(residuals, cotangent) -> tuple``
            returning one vector per direction input. Multiple cotangent columns
            at the same residual point use the transpose of ``columns``.

    Returns:
        Direction matrix with shape ``(output_size, k)``. A single column uses
        ``scalar``; explicit columns and vmapped direction seeds use ``columns``.
        State batches evaluate the action separately at each residual point.
    """
    leaves, tree = jax.tree.flatten(residuals)
    mask = tuple(eqx.is_array(x) for x in leaves)
    arrays = [x for x, active in zip(leaves, mask, strict=True) if active]
    static = tuple(x for x, active in zip(leaves, mask, strict=True) if not active)
    spec = _LinearActionSpec(
        scalar,
        columns,
        scalar_transpose,
        tree,
        mask,
        static,
        tuple(x.shape[0] for x in directions),
        output_size,
    )
    return _action_p.bind(*arrays, *directions, spec=spec, transpose=False)[0]


def _implementation(*args, spec, transpose):
    """Evaluate a linear action or its transpose using ordinary JAX operations.

    Args:
        args: Residual arrays followed by direction or cotangent matrices.
        spec: Static linear-map metadata.
        transpose: Whether to apply the transposed map.

    Returns:
        List of output matrices, with one column per input direction.
    """
    residuals = spec.residuals(args[: spec.residual_count])
    directions = args[spec.residual_count :]
    width = directions[0].shape[1]

    def apply(*values):
        if width == 1:
            return spec.scalar(residuals, *(x[:, 0] for x in values))[:, None]
        return spec.columns(residuals, *values)

    if transpose:
        if width == 1 and spec.scalar_transpose is not None:
            return [
                x[:, None]
                for x in spec.scalar_transpose(residuals, directions[0][:, 0])
            ]
        inputs = tuple(
            jax.ShapeDtypeStruct((n, width), directions[0].dtype)
            for n in spec.input_sizes
        )
        return list(jax.linear_transpose(apply, *inputs)(directions[0]))
    return [apply(*directions)]


def _abstract(*avals, spec, transpose):
    """Infer output types without evaluating the action.

    Args:
        avals: Abstract types of the residual and linear operands.
        spec: Static linear-map metadata.
        transpose: Whether to infer the transposed map's outputs.

    Returns:
        Abstract types with the map's row counts and shared column count.
    """
    sizes = spec.input_sizes if transpose else (spec.output_size,)
    return [avals[-1].update(shape=(n, avals[-1].shape[-1])) for n in sizes]


def _jvp(primals, tangents, *, spec, transpose):
    """Differentiate the action, including changes to its residual point.

    Args:
        primals: Residual and linear operands.
        tangents: Corresponding directions, including symbolic zeros.
        spec: Static linear-map metadata.
        transpose: Whether the action is transposed.

    Returns:
        Primal outputs and their directions. Higher derivatives differentiate
        the selected analytical implementation with JAX.
    """
    implementation = partial(_implementation, spec=spec, transpose=transpose)
    tangent = jax.jvp(
        implementation, tuple(primals), tuple(ad.instantiate_zeros(x) for x in tangents)
    )[1]
    return _action_p.bind(*primals, spec=spec, transpose=transpose), tangent


def _transpose(cotangents, *args, spec, transpose):
    """Transpose the linear operands while holding residuals fixed.

    Args:
        cotangents: Output cotangents, including symbolic zeros.
        args: Known residuals and known or undefined linear operands.
        spec: Static linear-map metadata.
        transpose: Whether the input action is already transposed.

    Returns:
        Cotangents for undefined linear operands; ``None`` for known operands.
        The result retains a primitive so batched VJPs share column preparation.
    """
    residuals, directions = args[: spec.residual_count], args[spec.residual_count :]
    if any(ad.is_undefined_primal(x) for x in residuals):
        raise ValueError("Linear-action residuals must be known during transposition.")
    values = _action_p.bind(
        *residuals,
        *(ad.instantiate_zeros(x) for x in cotangents),
        spec=spec,
        transpose=not transpose,
    )
    return [None] * spec.residual_count + [
        value if ad.is_undefined_primal(direction) else None
        for value, direction in zip(values, directions, strict=True)
    ]


def _batch(args, axes, *, spec, transpose):
    """Combine direction batches or map over distinct residual points.

    Args:
        args: Residual and linear operands, possibly batched.
        axes: Batch axis for each operand, or ``None`` for unbatched operands.
        spec: Static linear-map metadata.
        transpose: Whether the action is transposed.

    Returns:
        Batched output matrices and their leading batch axes.
    """
    count = spec.residual_count
    batched = [i for i, axis in enumerate(axes) if axis is not None]
    size = args[batched[0]].shape[axes[batched[0]]]
    if any(axis is not None for axis in axes[:count]):
        # Each state/model has its own linear map. Keep a primitive inside the
        # map so nested direction batching can still combine its columns.
        values = tuple(jnp.moveaxis(args[i], axes[i], 0) for i in batched)

        def at_point(slices):
            point = list(args)
            for i, value in zip(batched, slices, strict=True):
                point[i] = value
            return _action_p.bind(*point, spec=spec, transpose=transpose)

        outputs = jax.lax.map(at_point, values)
        return outputs, [0] * len(outputs)

    columns = []
    for value, axis in zip(args[count:], axes[count:], strict=True):
        value = (
            jnp.broadcast_to(value, (size, *value.shape))
            if axis is None
            else jnp.moveaxis(value, axis, 0)
        )
        width = value.shape[-1]
        columns.append(jnp.moveaxis(value, 0, 1).reshape(value.shape[1], size * width))
    outputs = _action_p.bind(*args[:count], *columns, spec=spec, transpose=transpose)
    return [jnp.moveaxis(x.reshape(x.shape[0], size, width), 1, 0) for x in outputs], [
        0
    ] * len(outputs)


_action_p = core.Primitive("soromox_linear_action")
_action_p.multiple_results = True
_action_p.def_impl(_implementation)
_action_p.def_abstract_eval(_abstract)
ad.primitive_jvps[_action_p] = _jvp
ad.primitive_transposes[_action_p] = _transpose
batching.primitive_batchers[_action_p] = _batch
mlir.register_lowering(
    _action_p, mlir.lower_fun(_implementation, multiple_results=True)
)
