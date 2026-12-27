"""Explicit derivative requests, structured seeds and reusable products."""

from __future__ import annotations

from dataclasses import dataclass, field
from inspect import signature
from threading import local
from typing import Any

from . import arrays as storage
from .queries import UnsupportedQueryError


@dataclass
class InputCotangents:
    """Reverse products in input storage order with shared rows summed.

    Args:
        params: Parameter cotangents.
        state: State cotangents.
        control: Command cotangents.
        external_force: Generalized load cotangents.
        acceleration: Acceleration cotangents for inverse dynamics.
    """

    params: Any = None
    state: Any = None
    control: Any = None
    external_force: Any = None
    acceleration: Any = None


class Linearization:
    """Retain one primal evaluation until explicitly closed.

    Args:
        modes: Requested derivative products.
        push: Apply the linear map to input tangents.
        pull: Apply the transpose map to an output cotangent.
    """

    def __init__(self, modes, push, pull):
        self.modes = modes
        self._push = push
        self._pull = pull

    def close(self):
        """Release the forward and reverse recordings."""
        self._push = self._pull = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def jvp(self, **directions):
        """Apply a forward product.

        Args:
            **directions: Tangents keyed by primal argument name.

        Returns:
            Directional variation with the primal output structure.
        """
        if self._push is None or "jvp" not in self.modes:
            raise RuntimeError("JVP unavailable or recording closed")
        return self._push(directions)

    def vjp(self, seed):
        """Apply a transpose product.

        Args:
            seed: Cotangent matching the primal result.

        Returns:
            Cotangents keyed by primal argument.
        """
        if self._pull is None or "vjp" not in self.modes:
            raise RuntimeError("VJP unavailable or recording closed")
        return self._pull(seed)


@dataclass(frozen=True)
class DifferentiableQuery:
    """Bind a runtime operation to its requested derivative products.

    Args:
        runtime: Prepared model and backend.
        name: Public query name.
        operation: Bound primal query or step.
        derivative_mode: Mixed, analytic or autodiff rule selection.
        modes: Requested JVP and VJP directions.
        wrt: Active operands or typed parameter references.
    """

    runtime: Any
    name: str
    operation: Any
    derivative_mode: str
    modes: tuple
    wrt: tuple
    _cache: local = field(default_factory=local, init=False, compare=False, repr=False)
    """Private backend plans for the calling thread, excluding numerical partials."""

    def __post_init__(self):
        if self.derivative_mode not in ("mixed", "analytic", "autodiff"):
            raise ValueError("Choose mixed, analytic or autodiff")
        if not self.modes or not set(self.modes) <= {"jvp", "vjp"}:
            raise ValueError("Expected jvp and/or vjp")
        if len(set(self.wrt)) != len(self.wrt):
            raise ValueError("Duplicate derivative input")
        if len(self.runtime.groups) != 1:
            raise UnsupportedQueryError(
                "Linearization currently requires homogeneous worlds"
            )
        for ref in self.wrt:
            if isinstance(ref, str):
                if (
                    ref not in signature(self.operation).parameters
                    or ref not in InputCotangents.__annotations__
                ):
                    raise ValueError(f"Invalid derivative operand {ref}")
            elif storage.field_key(ref)[0] not in self.runtime.groups:
                raise ValueError("Foreign derivative field")
        self.runtime._ops.products.check(self)

    def __call__(self, *args, **kwargs):
        return self.operation(*args, **kwargs)

    def explain(self):
        """Report the bound policy and available directions.

        Returns:
            Operation name, active inputs, backend and rule selection.
        """
        return {
            "operation": self.name,
            "backend": self.runtime.backend,
            "derivative_mode": self.derivative_mode,
            "modes": self.modes,
            "wrt": self.wrt,
        }

    def linearize(self, *args, **kwargs):
        """Evaluate once and retain the linear map.

        Args:
            *args: Positional primal operands.
            **kwargs: Named primal operands, including frame or external load.

        Returns:
            Primal result and an explicitly closeable recording.
        """
        values = signature(self.operation).bind(*args, **kwargs).arguments
        if any(k in values for k in ("status", "errors", "workspace", "out")):
            raise UnsupportedQueryError("Linearize with independent eager outputs")
        active = {
            k: v
            for k, v in values.items()
            if k in InputCotangents.__annotations__ and v is not None
        }
        if self.wrt:
            names = {k if isinstance(k, str) else "params" for k in self.wrt}
            if not names <= active.keys():
                raise ValueError("Requested derivative input missing")
            active = {k: v for k, v in active.items() if k in names}
        return self.runtime._ops.products.linearize(self, values, active)

    def jvp(self, *args, tangents, **kwargs):
        """Compute one directional product.

        Args:
            *args: Primal inputs.
            tangents: Mapping of input names to tangent containers.
            **kwargs: Named inputs.

        Returns:
            Primal and directional derivative.
        """
        value, record = self.linearize(*args, **kwargs)
        with record:
            return value, record.jvp(**tangents)

    def vjp(self, *args, seed, **kwargs):
        """Compute one transpose product.

        Args:
            *args: Primal inputs.
            seed: Output cotangent.
            **kwargs: Named inputs.

        Returns:
            Primal and input gradients.
        """
        value, record = self.linearize(*args, **kwargs)
        with record:
            return value, record.vjp(seed)


def inputs(binding, active):
    """Select storage leaves and build the inverse packing operation.

    Args:
        binding: Query derivative selection.
        active: Primal operands requested by the caller.

    Returns:
        Flat array list and an unpacking callable.
    """
    refs = {storage.field_key(k) for k in binding.wrt if not isinstance(k, str)}

    def entries(name, data):
        if isinstance(data, storage.Data):
            return {
                k: x
                for k, x in data._leaves.items()
                if not isinstance(data, storage.Parameters) or not refs or k in refs
            }
        return {None: data}

    selected = {
        (name, key): x
        for name, data in active.items()
        for key, x in entries(name, data).items()
    }

    def unpack(arrays, *, gradients=False):
        result = dict(active)
        for name, data in active.items():
            if isinstance(data, storage.Data):
                result[name] = (
                    data.tangent()
                    if gradients
                    else type(data)(data.runtime, data._leaves.copy())
                )
        for (name, key), array in zip(selected, arrays, strict=True):
            if key is None:
                result[name] = array
            else:
                result[name]._leaves[key] = array
        return result

    def pack(directions):
        if not directions.keys() <= active.keys():
            raise ValueError("Direction outside selected inputs")
        seeds = []
        for (name, key), x in selected.items():
            if name not in directions:
                seeds.append(binding.runtime._ops.products.zeros_like(x))
                continue
            data = directions[name]
            if key is not None:
                if (
                    not isinstance(data, type(active[name]))
                    or data.runtime is not binding.runtime
                ):
                    raise ValueError("Tangent must match its primal")
                data = data._leaves[key]
            binding.runtime._ops.validate(binding.runtime, data, "direction")
            if data.shape != x.shape:
                raise ValueError("Direction shape mismatch")
            seeds.append(data)
        return tuple(seeds)

    return selected, pack, unpack
