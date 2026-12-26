"""Select devices for isolated Warp tests."""

import pytest
import warp as wp


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request: pytest.FixtureRequest) -> str:
    """Select the CPU or the first available CUDA device.

    Args:
        request: Parametrized device name.

    Returns:
        The Warp device alias. Skip CUDA cases when the device is absent.
    """
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param
