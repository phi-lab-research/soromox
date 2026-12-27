"""Geometry with a Warp installation."""

from tests.execution.geometry_cases import check_geometry


def test_geometry(device):
    """Verify the requested device.

    Args:
        device: Warp device.
    """
    check_geometry(
        lambda m, n: m.prepare(
            backend="warp", device=device, dtype="float64", num_worlds=n
        ),
        lambda x: x.numpy(),
    )
