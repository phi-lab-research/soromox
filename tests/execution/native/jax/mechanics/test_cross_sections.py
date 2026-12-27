"""JAX material contours in eager and compiled queries."""

import jax
import numpy as np

from examples.runtime.mechanisms import bending_rod
from tests.execution.cross_section_cases import check_cross_sections


def test_cross_sections() -> None:
    """Check sampled poses, axes, cross section dimensions and validation."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_cross_sections(
            lambda m, n: m.prepare(
                backend="jax", device="cpu", dtype="float64", num_worlds=n
            ),
            np.asarray,
        )


def test_compiled_contours() -> None:
    """Trace the first query and evaluate it again with a changed curvature."""
    model = bending_rod()
    run = model.prepare(backend="jax", device="cpu", num_worlds=2)
    params = run.parameters()
    tip = model.spec.root.tip
    evaluate = jax.jit(
        lambda p, x: run.cross_section_contours(p, x, tip, errors="return")
    )
    straight, status = evaluate(params, run.state(params))
    status.raise_if_failed()
    q = run.import_arrays(np.array([[0.0], [2.0]], dtype=np.float32))
    bent, status = evaluate(params, run.state(params, q=q))
    status.raise_if_failed()
    np.testing.assert_allclose(bent[0], straight[0])
    np.testing.assert_allclose(bent[1, :, 1].mean(), (1 - np.cos(0.4)) / 2, atol=1e-6)
