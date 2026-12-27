"""Warp material contours on CPU and CUDA."""

import numpy as np
import pytest

from examples.runtime.mechanisms import bending_rod
from soromox import ModelRuntime
from soromox import model as sm
from soromox.execution.warp.mechanics import cross_sections
from tests.execution.cross_section_cases import check_cross_sections, rod_model


def test_cross_sections(device: str) -> None:
    """Check sampled poses, axes, cross section dimensions and validation.

    Args:
        device: Warp device.
    """
    check_cross_sections(
        lambda m, n: m.prepare(
            backend="warp", device=device, dtype="float64", num_worlds=n
        ),
        lambda x: x.numpy(),
    )


def test_grouped_contours(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reuse reference grids for interleaved models and distinct sample counts.

    Args:
        device: Warp device.
        monkeypatch: Detect any repeated grid construction.
    """
    a = bending_rod()
    b = rod_model(sm.CrossSection.circular(radius=0.005))
    run = ModelRuntime.from_models([a, b, a], backend="warp", device=device)
    params = run.parameters()
    state = run.state(params)
    targets = {a: a.spec.root.tip, b: b.spec.root.frame(fraction=((0.0, 1.0),))}
    with pytest.raises(ValueError, match="each distinct model"):
        run.cross_section_contours(params, state, {a: a.spec.root.tip})
    rings, status = run.cross_section_contours(params, state, targets, errors="return")
    assert rings[a].shape == (2, 32, 3)
    assert rings[b].shape == (1, 2, 32, 3)
    np.testing.assert_array_equal(status.code.numpy(), [0, 0, 0])
    monkeypatch.setattr(
        cross_sections, "reference_grid", lambda *_: pytest.fail("rebuilt grid")
    )
    again = run.cross_section_contours(params, state, targets)
    np.testing.assert_allclose(again[a].numpy()[:, 0, 1], 0.006)
    np.testing.assert_allclose(again[b].numpy()[0, :, 0, 1], 0.005)
