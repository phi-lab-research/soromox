"""Backend settings. Import numerical operations from their implementation modules."""

from .config import (
    DEFAULT_GVS_BLOCK_DIM,
    DEFAULT_GVS_LARGE_BLOCK_DIM,
    DEFAULT_PCS_BLOCK_DIM,
    DEFAULT_PLANAR_PCS_BLOCK_DIM,
    ExecutionBackend,
    GVSBackendParams,
    InertiaSolver,
    PCSBackendParams,
    default_gvs_block_dim,
)

__all__ = [
    "DEFAULT_GVS_BLOCK_DIM",
    "DEFAULT_GVS_LARGE_BLOCK_DIM",
    "DEFAULT_PCS_BLOCK_DIM",
    "DEFAULT_PLANAR_PCS_BLOCK_DIM",
    "ExecutionBackend",
    "GVSBackendParams",
    "InertiaSolver",
    "PCSBackendParams",
    "default_gvs_block_dim",
]
