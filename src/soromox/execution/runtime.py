"""Prepare backend bindings without tracing or launching a simulation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from . import backends
from .queries import Query, UnsupportedQueryError
from .worlds import group_worlds

if TYPE_CHECKING:
    from ..model import Model


class ModelRuntime:
    """Bind built models and their world order to one execution backend."""

    def __init__(
        self,
        models: Sequence[Model],
        *,
        backend: str,
        device: str | None = None,
        dtype: str = "float32",
    ) -> None:
        """Prepare layout and device metadata.

        Args:
            models: One built model per world.
            backend: Explicit numerical backend.
            device: Backend device name or its default.
            dtype: Floating point precision, float32 or float64.
        """
        self.models = tuple(models)
        self.groups = group_worlds(self.models)
        self.num_worlds = len(self.models)
        if backend == "jax" and len(self.groups) > 1:
            raise UnsupportedQueryError(
                "jax requires one built model repeated across homogeneous worlds"
            )
        if dtype not in ("float32", "float64"):
            raise ValueError("Choose float32 or float64")
        self.dtype = dtype
        self.backend = backend
        self._ops = backends.load_backend(backend)
        self.device = self._ops.select_device(device, dtype)
        self._queries: dict[str, Query] = {}

    @classmethod
    def from_models(
        cls,
        models: Sequence[Model],
        *,
        backend: str,
        device: str | None = None,
        dtype: str = "float32",
    ) -> ModelRuntime:
        """Bind an ordered batch of built models.

        Args:
            models: World order. Repeat a model to share its layout.
            backend: Explicit numerical backend.
            device: Backend device name or its default.
            dtype: Floating point precision.

        Returns:
            A runtime with stable global world IDs.
        """
        return cls(models, backend=backend, device=device, dtype=dtype)

    def query(self, name: str, **options: Any) -> Query:
        """Resolve all structural requirements before any numerical launch.

        Args:
            name: Public query name.
            **options: Requested capabilities.

        Returns:
            A cached callable for this runtime.

        Raises:
            UnsupportedQueryError: If a model or option has no implementation.
        """
        if options:
            raise UnsupportedQueryError(
                f"{self.backend} {name}: unsupported options {tuple(options)}"
            )
        if name == "step":
            raise UnsupportedQueryError(
                "Bind an integrator with a method and dt before requesting step"
            )
        if name not in self._queries:
            for model, ids in self.groups.items():
                parents = [edge.parent.owner for edge in model.spec.connections]
                if len(set(parents)) != len(parents) or model.spec.closures:
                    raise UnsupportedQueryError(
                        f"{self.backend} {name}, worlds {ids}: branches and closures are unsupported"
                    )
                reason = self._ops.unsupported(model, name)
                if reason:
                    raise UnsupportedQueryError(
                        f"{self.backend} {name}, model {model.spec.root.name}, worlds {ids}: {reason}"
                    )
            self._queries[name] = Query(self, name, self._ops.resolve(self, name))
        return self._queries[name]

    def explain(self, name: str) -> dict:
        """Inspect a query without launching it.

        Args:
            name: Public query name.

        Returns:
            Resolved binding or an explanation of missing support.
        """
        try:
            return self.query(name).explain()
        except UnsupportedQueryError as error:
            return {
                "operation": name,
                "backend": self.backend,
                "unsupported": str(error),
            }
