"""Native recursive dynamics."""

from tests.execution.recursive_cases import check_recursion


def test_recursion(device: str) -> None:
    """Exercise Warp recursive dynamics.

    Args:
        device: Execution device.
    """
    check_recursion("warp", device, lambda x: x.numpy())
