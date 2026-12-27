"""Check the spatial exponential and its derivatives."""

from .samples import check_exponential


def test_spatial_exponential(device: str) -> None:
    """Check the SE(3) pose, action, total derivative and spatial acceleration.

    Args:
        device: Warp device alias.
    """
    check_exponential(device, is_planar=False)
