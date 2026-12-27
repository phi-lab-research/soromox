"""Derivative products in Warp."""

import warp as wp

from tests.execution.derivative_cases import check_products


def test_products(device):
    """Exercise both physical references.

    Args:
        device: CPU or CUDA device.
    """
    check_products(
        lambda m: m.prepare(
            backend="warp", device=device, num_worlds=2, dtype="float64"
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )
