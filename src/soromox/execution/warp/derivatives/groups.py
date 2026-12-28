"""Bind derivative queries to compatible groups of Warp worlds."""

from dataclasses import dataclass, replace
from typing import Any

import warp as wp

from ...actuation.queries import StateDerivative
from ...arrays import Data, State
from ...derivatives import DifferentiableQuery, InputCotangents, Linearization
from ..groups import LayoutGroup, combine, partition, split
from ..layouts import entities


@dataclass
class _DerivativeQueryGroup(LayoutGroup):
    """A layout group with a derivative query bound to its local runtime.

    Args:
        runtime: Local execution runtime.
        spans: First packed row and world count for each original model.
        owners: Mapping from original entities to local parameter owners.
        query: Local operation, selected inputs and derivative policy.
    """

    query: DifferentiableQuery


def _bind_derivative_groups(
    binding: DifferentiableQuery, separate: bool
) -> list[_DerivativeQueryGroup]:
    """Cache local bindings for identical graphs and spatial layouts.

    Args:
        binding: World selection and requested derivative policy.
        separate: Preserve model-specific frame or load selections.

    Returns:
        Layout groups with their bound derivative queries.
    """
    cache = binding._cache
    if getattr(cache, "separate", None) == separate:
        return cache.groups
    run = binding.runtime
    selections = None
    if any(not isinstance(ref, str) for ref in binding.wrt):
        selections = {
            model: tuple(
                (
                    tuple(
                        entities(model).index(x.spec) for x in ref.selection.entities
                    ),
                    ref.name,
                )
                for ref in binding.wrt
                if not isinstance(ref, str) and ref.owner is model
            )
            for model in run.groups
        }
    batches = []
    for group in partition(run, selections, separate=separate):
        local = group.runtime
        first = local.models[0]
        if binding.name == "step":
            operation = replace(binding.operation.__self__, runtime=local).step
        else:
            operation = local.query(binding.name)
        wrt = tuple(
            ref for ref in binding.wrt if isinstance(ref, str) or ref.owner is first
        )
        query = replace(binding, runtime=local, operation=operation, wrt=wrt)
        batches.append(_DerivativeQueryGroup(local, group.spans, group.owners, query))
    cache.groups, cache.separate = batches, separate
    return batches


def linearize(
    binding: DifferentiableQuery, values: dict[str, Any], active: dict[str, Any]
) -> tuple[Any, Linearization]:
    """Record one homogeneous batch per compatible group.

    Args:
        binding: Requested derivative inputs, coordinates and directions.
        values: Bound arguments in global model order.
        active: Selected primal operands.

    Returns:
        Grouped values and a reusable pair of global product callbacks.
    """
    run = binding.runtime
    separate = "target" in values or binding.name == "dynamics_terms"
    groups = _bind_derivative_groups(binding, separate)

    def select(group: _DerivativeQueryGroup, x: Any) -> Any:
        """Select a model mapping or pack an owned container.

        Args:
            group: Active layout.
            x: Argument in caller storage.

        Returns:
            The argument in local homogeneous storage.
        """
        if isinstance(x, Data):
            if x.runtime is not run:
                raise ValueError("Expected operands from this runtime")
            return group.pack(x)
        if isinstance(x, dict):
            if x.keys() != run.groups.keys():
                raise ValueError("Supply one operand per model")
            if separate:
                return x[group.runtime.models[0]]
            data = Data(run, {(m, None, "vector"): a for m, a in x.items()})
            return group.pack(data)._leaves[group.runtime.models[0], None, "vector"]
        if isinstance(x, wp.array):
            raise ValueError("Supply heterogeneous vector operands by model")
        return x

    operands = [{k: select(group, x) for k, x in values.items()} for group in groups]
    records = []
    parts = {}
    for group, args in zip(groups, operands, strict=True):
        value, record = group.query.linearize(**args)
        records.append((group, record))
        parts.update(split(group, value))
    primal = combine(run, parts)

    def push(directions: dict[str, Any]) -> Any:
        """Apply selected input directions and preserve world ordering.

        Args:
            directions: Global tangents by input name.

        Returns:
            Directional result matching the primal layout.
        """
        if not directions.keys() <= active.keys():
            raise ValueError("Direction outside selected inputs")
        for name, direction in directions.items():
            source = active[name]
            if isinstance(source, Data) and (
                not isinstance(direction, type(source)) or direction.runtime is not run
            ):
                raise ValueError("Expected a matching tangent container")
            if isinstance(source, dict) and (
                not isinstance(direction, dict)
                or direction.keys() != source.keys()
                or any(direction[m].shape != a.shape for m, a in source.items())
            ):
                raise ValueError("Direction shape mismatch")
            if isinstance(source, Data):
                for key, x in source._leaves.items():
                    shape = x.shape
                    if binding.coordinates == "tangent" and key[2] == "q":
                        shape = source._leaves[key[0], None, "v"].shape
                    if direction._leaves[key].shape != shape:
                        raise ValueError("Direction shape mismatch")
        parts = {}
        for group, record in records:
            local = {
                k: select(group, x)
                for k, x in directions.items()
                if k != "params"
                or not binding.wrt
                or any(a == "params" or not isinstance(a, str) for a in group.query.wrt)
            }
            parts.update(split(group, record.jvp(**local)))
        return combine(run, parts)

    def pull(seed: Any) -> InputCotangents:
        """Transpose each layout’s derivative instructions and reduce broadcast inputs.

        Args:
            seed: Output cotangents in the primal layout.

        Returns:
            Input gradients in the original shared or per-world shapes.
        """
        if type(seed) is not type(primal):
            raise ValueError("Cotangent structure mismatch")
        if isinstance(seed, State):
            if seed.runtime is not run or seed._leaves.keys() != primal._leaves.keys():
                raise ValueError("Expected a matching state cotangent")
            for key, x in primal._leaves.items():
                if binding.coordinates == "tangent" and key[2] == "q":
                    x = primal._leaves[key[0], None, "v"]
                if seed._leaves[key].shape != x.shape:
                    raise ValueError("Cotangent shape mismatch")
        if isinstance(seed, StateDerivative):
            for directions, outputs in zip(seed, primal, strict=True):
                if (
                    not isinstance(directions, dict)
                    or directions.keys() != outputs.keys()
                    or any(directions[m].shape != a.shape for m, a in outputs.items())
                ):
                    raise ValueError("Cotangent shape mismatch")
        if isinstance(seed, dict) and not separate:
            if seed.keys() != primal.keys():
                raise ValueError("Supply one cotangent per model")
            for model, x in seed.items():
                run._ops.validate(run, x, "cotangent")
                if x.shape != primal[model].shape:
                    raise ValueError("Cotangent shape mismatch")
            seed = Data(run, {(m, None, "seed"): x for m, x in seed.items()})
        result = {
            k: type(x)(run, {}) if isinstance(x, Data) else {}
            for k, x in active.items()
        }
        for group, record in records:
            local = (
                StateDerivative(*(select(group, x) for x in seed))
                if isinstance(seed, StateDerivative)
                else select(group, seed)
            )
            if type(local) is Data:
                local = local._leaves[group.runtime.models[0], None, "seed"]
            gradients = record.vjp(local)
            for k, x in active.items():
                grad = getattr(gradients, k)
                if isinstance(x, Data):
                    if grad is None or (binding.wrt and not group.query.wrt):
                        result[k]._leaves.update(
                            {
                                key: wp.zeros_like(a)
                                for key, a in x._leaves.items()
                                if key[0] in group.spans
                            }
                        )
                    else:
                        result[k]._leaves.update(group.pack(x, reverse=grad)._leaves)
                else:
                    local_grad = Data(
                        group.runtime, {(group.runtime.models[0], None, "vector"): grad}
                    )
                    original = Data(run, {(m, None, "vector"): a for m, a in x.items()})
                    result[k].update(
                        {
                            m: a
                            for (m, _, _), a in group.pack(
                                original, reverse=local_grad
                            )._leaves.items()
                        }
                    )
        return InputCotangents(**result)

    return primal, Linearization(binding.modes, push, pull)
