"""Check the planar exponential and its derivatives."""

from .samples import check_exponential


def test_planar_exponential(device: str) -> None:
    """Check the SE(2) pose, action, total derivative and spatial acceleration.

    Args:
        device: Warp device alias.
    """
    check_exponential(device, is_planar=True)
