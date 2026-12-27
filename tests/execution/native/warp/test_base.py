"""Native floating base motion."""

from tests.execution.base_cases import check_base


def test_base(device):
    """Exercise Warp roots.

    Args:
        device: Execution device.
    """
    check_base("warp", device, lambda x: x.numpy())
