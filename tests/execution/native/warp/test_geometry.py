"""Geometry with a Warp installation."""

from tests.execution.geometry_cases import check_geometry


def test_geometry(device: str) -> None:
    """Check mechanical frames and cross sections on the selected Warp device.

    Args:
        device: Warp device.
    """
    check_geometry(
        lambda m, n: m.prepare(
            backend="warp", device=device, dtype="float64", num_worlds=n
        ),
        lambda x: x.numpy(),
    )
