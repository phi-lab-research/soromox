"""Bindings for operations supported by a prepared model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .runtime import ModelRuntime


ErrorPolicy = Literal["raise", "return"]


class UnsupportedQueryError(NotImplementedError):
    """A requested operation has no implementation for the selected layout."""


@dataclass(frozen=True)
class Query(ABC):
    """A resolved operation over the runtime's worlds.

    Args:
        runtime: Owner of all input data.
        name: Requested operation.
        evaluate: Backend implementation returning a value and device status.
    """

    runtime: ModelRuntime
    name: str
    evaluate: Callable

    def explain(self) -> dict[str, Any]:
        """Describe the binding without launching numerical work.

        Returns:
            Operation, backend, precision, device, world groups and a
            mapping from link names to motion models for each group.
            A deformable link reports its local plane and strain order.
            Its base and neighboring links may still move in three dimensions.
        """
        runtime = self.runtime
        return {
            "operation": self.name,
            "backend": runtime.backend,
            "device": str(runtime.device),
            "dtype": runtime.dtype,
            "worlds": tuple(runtime.groups.values()),
            "links": tuple(
                {
                    item.link.name: "rigid body"
                    if item.spatial_discretization is None
                    else "rigid reference shape"
                    if item.spatial_discretization.basis is None
                    else ("planar " if item.link.strain_plane == "xy" else "spatial ")
                    + "constant strain"
                    if item.spatial_discretization.basis.order == 0
                    else ("planar " if item.link.strain_plane == "xy" else "spatial ")
                    + "variable strain"
                    for item in model.link_layouts
                }
                for model in runtime.groups
            ),
        }

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Evaluate the operation with the signature of its query family.

        Args:
            *args: Primary operands defined by the query.
            **kwargs: Named operands and supported execution options.

        Returns:
            Native results, optionally paired with diagnostics.
        """
