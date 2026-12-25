"""Bindings for operations supported by a prepared model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .runtime import ModelRuntime


class UnsupportedQueryError(NotImplementedError):
    """A requested operation has no implementation for the selected layout."""


@dataclass(frozen=True)
class Query:
    """A resolved operation over the runtime's worlds.

    Args:
        runtime: Owner of all input data.
        name: Requested operation.
        evaluate: Backend implementation returning a value and device status.
    """

    runtime: ModelRuntime
    name: str
    evaluate: Callable

    def explain(self) -> dict:
        """Describe the binding without launching numerical work.

        Returns:
            Backend, operation, dtype, device and world groups.
        """
        run = self.runtime
        return {
            "operation": self.name,
            "backend": run.backend,
            "device": str(run.device),
            "dtype": run.dtype,
            "worlds": tuple(run.groups.values()),
        }

    def __call__(self, *args: Any, errors: str = "raise", **kwargs: Any) -> Any:
        """Evaluate one operation with explicit failure handling.

        Args:
            *args: Operation inputs.
            errors: Return device diagnostics or raise eagerly.
            **kwargs: Operation options including destination buffers.

        Returns:
            The value, or the pair of value and status in return mode.
        """
        if errors not in ("raise", "return"):
            raise ValueError("Choose errors='raise' or errors='return'")
        for data in (*args, *kwargs.values()):
            if getattr(data, "runtime", self.runtime) is not self.runtime:
                raise ValueError("Operands must belong to this runtime")
        value, status = self.evaluate(*args, **kwargs)
        if errors == "return":
            return value, status
        status.raise_if_failed()
        return value
