"""Launch ordered Warp operations on CPU and CUDA."""

from collections.abc import Callable


def run_sequence(commands: list[Callable[[], None]]) -> None:
    """Run bound commands in dependency order.

    Args:
        commands: Prepared launches, clears or copies.

    Returns:
        None. Submit each operation to the selected device.
    """
    for command in commands:
        command()
