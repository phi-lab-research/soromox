"""Provide native devices without importing JAX in Warp-only installations."""

from importlib.util import find_spec

import pytest

if find_spec("jax") is not None:
    from ._jax_fixtures import (
        make_gvs_model,
        make_pcs_model,
        make_planar_pcs_model,
        native_gvs_device,
        state_batch,
    )

    __all__ = [
        "make_gvs_model",
        "make_pcs_model",
        "make_planar_pcs_model",
        "native_gvs_device",
        "state_batch",
    ]


@pytest.fixture(scope="module", params=["cpu", "cuda:0"])
def native_warp_device(request):
    """Exercise native Warp arrays on each available device.

    Args:
        request: Pytest fixture request containing the device alias.

    Returns:
        The requested Warp device when available.
    """
    wp = pytest.importorskip("warp")
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("Native Warp CUDA validation requires a CUDA device.")
    return wp.get_device(request.param)
