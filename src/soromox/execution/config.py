"""User-facing configuration for optional system execution backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ExecutionBackend = Literal["auto", "jax", "warp"]
InertiaSolver = Literal["auto", "dense", "spatial"]

DEFAULT_PLANAR_PCS_BLOCK_DIM = 128
DEFAULT_PCS_BLOCK_DIM = 192
DEFAULT_GVS_BLOCK_DIM = 64
DEFAULT_GVS_LARGE_BLOCK_DIM = 320


def _validate_warp_block_dim(value: int) -> int:
    """Validate a CUDA thread-block dimension used by PCS Warp kernels.

    Args:
        value: Requested threads per block. The value must contain whole CUDA
            warps and remain within CUDA's portable per-block limit.

    Returns:
        ``value`` unchanged after validation.

    Raises:
        TypeError: If ``value`` is not an integer or is a boolean.
        ValueError: If ``value`` is outside ``[32, 1024]`` or is not divisible
            by 32.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            "warp_block_dim must be an integer multiple of 32, "
            f"got {type(value).__name__}."
        )
    if value < 32 or value > 1024 or value % 32 != 0:
        raise ValueError(
            f"warp_block_dim must be a multiple of 32 between 32 and 1024, got {value}."
        )
    return value


@dataclass(frozen=True)
class PCSBackendParams:
    """Tune execution of the optional PlanarPCS and PCS Warp kernels.

    Backend parameters are intentionally separate from the ``backend`` choice:
    ``backend`` selects ``"auto"``, ``"jax"``, or ``"warp"``, whereas this
    object configures the selected PCS implementation. Keeping the options in
    one typed object allows future tuning parameters to be added without
    expanding the system constructors with backend-specific keywords.

    Attributes:
        warp_block_dim: CUDA threads per persistent dynamics block. It must be
            a multiple of 32 between 32 and 1024. The recommended defaults are
            128 for :class:`~soromox.systems.pcs.PlanarPCS` and 192 for
            :class:`~soromox.systems.pcs.PCS`.
    """

    warp_block_dim: int

    def __post_init__(self) -> None:
        """Validate the immutable launch configuration.

        Returns:
            None.

        Raises:
            TypeError: If :attr:`warp_block_dim` is not an integer.
            ValueError: If :attr:`warp_block_dim` is not a supported CUDA block
                dimension.
        """

        _validate_warp_block_dim(self.warp_block_dim)


@dataclass(frozen=True)
class GVSBackendParams:
    """Configure GVS inertia assembly and native Warp launches.

    Attributes:
        jax_inertia_assembly: ``"auto"``, ``"recursive"``, or ``"projection"``.
            Projection contracts body Jacobians with inertia actions; recursive
            assembly accumulates subtree wrenches. Auto uses projection on CUDA
            and recursive assembly elsewhere, independently of model size and
            strain family. This controls JAX assembly only.
        warp_block_dim: CUDA threads per persistent dynamics and body-state
            recurrence block. It must be a multiple of 32 between 32 and 1024.
            This object defaults to 64. When backend parameters are omitted,
            GVS selects a model-sized value between 64 and 320.
    """

    warp_block_dim: int = DEFAULT_GVS_BLOCK_DIM
    jax_inertia_assembly: Literal["auto", "recursive", "projection"] = "auto"

    def __post_init__(self) -> None:
        """Validate the immutable launch configuration.

        Returns:
            None.

        Raises:
            TypeError: If :attr:`warp_block_dim` is not an integer.
            ValueError: If :attr:`warp_block_dim` is not a supported CUDA block
                dimension or the inertia-assembly choice is unknown.
        """

        _validate_warp_block_dim(self.warp_block_dim)
        if self.jax_inertia_assembly not in ("auto", "recursive", "projection"):
            raise ValueError(
                "jax_inertia_assembly must be 'auto', 'recursive', or 'projection'."
            )


def default_gvs_block_dim(num_dofs: int) -> int:
    """Return the default GVS cooperative block size for a model shape.

    Args:
        num_dofs: Number of active generalized coordinates in the model.

    Returns:
        The coordinate count plus two force columns, rounded up to a multiple
        of 64 and bounded between 64 and 320 threads. This avoids idle warps
        in smaller systems and repeated column sweeps in medium systems.

    Raises:
        TypeError: If ``num_dofs`` is not an integer or is a boolean.
        ValueError: If ``num_dofs`` is not positive.
    """

    if isinstance(num_dofs, bool) or not isinstance(num_dofs, int):
        raise TypeError("num_dofs must be an integer.")
    if num_dofs < 1:
        raise ValueError("num_dofs must be positive.")
    columns = num_dofs + 2
    return min(
        DEFAULT_GVS_LARGE_BLOCK_DIM,
        ((columns + DEFAULT_GVS_BLOCK_DIM - 1) // DEFAULT_GVS_BLOCK_DIM)
        * DEFAULT_GVS_BLOCK_DIM,
    )


__all__ = [
    "ExecutionBackend",
    "InertiaSolver",
    "DEFAULT_GVS_BLOCK_DIM",
    "DEFAULT_GVS_LARGE_BLOCK_DIM",
    "DEFAULT_PCS_BLOCK_DIM",
    "DEFAULT_PLANAR_PCS_BLOCK_DIM",
    "GVSBackendParams",
    "PCSBackendParams",
    "default_gvs_block_dim",
]
