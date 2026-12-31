"""Device selectors common to all backends."""

import pytest

from soromox.execution.devices import parse_device


def test_local_index() -> None:
    """Preserve the default device and an explicit zero as distinct requests."""
    assert parse_device("cpu") == ("cpu", None)
    assert parse_device("cuda:0") == ("cuda", 0)
    assert parse_device("gpu:10") == ("gpu", 10)


@pytest.mark.parametrize("name", ["", ":1", "cuda:", "cpu:-1", "gpu:1:2"])
def test_invalid_device(name: str) -> None:
    """Reject malformed selectors before initializing a backend.

    Args:
        name: Invalid platform or index.
    """
    with pytest.raises(ValueError, match="Invalid device"):
        parse_device(name)
