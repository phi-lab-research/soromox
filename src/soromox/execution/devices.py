"""Validate device selectors before asking a backend to resolve them."""


def parse_device(device: str) -> tuple[str, int | None]:
    """Separate the backend platform from its optional local index.

    Args:
        device: Platform name, optionally followed by a colon and local index.

    Returns:
        Platform and the explicitly requested index, if any.

    Raises:
        ValueError: If the name is empty or the index is invalid.
    """
    platform, separator, index = device.partition(":")
    if not platform or (separator and not index.isdecimal()):
        raise ValueError(f"Invalid device {device!r}")
    return platform, int(index) if separator else None
