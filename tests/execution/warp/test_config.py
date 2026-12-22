"""Tests for user-visible Warp launch configuration."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from soromox.execution import GVSBackendParams
from soromox.execution.warp import batches
from soromox.execution.warp.config import gvs_block_dim


@pytest.mark.parametrize(
    ("num_dofs", "expected"),
    [
        (1, 64),
        (62, 64),
        (63, 128),
        (64, 128),
        (65, 128),
        (126, 128),
        (127, 192),
        (190, 192),
        (191, 256),
        (254, 256),
        (255, 320),
        (256, 320),
        (1024, 320),
    ],
)
def test_gvs_uses_bounded_column_block_sizes(num_dofs: int, expected: int) -> None:
    """Check column-rounding boundaries, the GPU cap, and single-lane CPU execution."""

    assert gvs_block_dim(num_dofs, gpu=True) == expected
    assert gvs_block_dim(num_dofs, gpu=False) == 1


def test_gvs_executor_uses_model_owned_gpu_block_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Route GVS execution through the public backend parameters."""

    model = SimpleNamespace(
        backend_params=GVSBackendParams(warp_block_dim=256),
    )
    monkeypatch.setattr(batches.jax, "default_backend", lambda: "gpu")
    assert batches._gvs_model_block_dim(model) == 256

    monkeypatch.setattr(batches.jax, "default_backend", lambda: "cpu")
    assert batches._gvs_model_block_dim(model) == 1
