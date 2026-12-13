"""Warp-native building blocks for accelerated system execution.

The family subpackages separate reusable mechanics kernels from Soromox's
JAX-facing dispatch machinery. The :mod:`.gvs` and :mod:`.pcs` packages expose
runtime operands, workspace-shape contracts, raw kernels, and direct launch
functions that external Warp-native integrators can use with preallocated
buffers. Public kernel symbols are loaded lazily and require the optional
``warp-lang`` package only when requested.

Use WarpEvaluator to prepare forward launches for PCS and GVS or to record
GVS dynamics and sample kinematics on a native Warp tape.

Loader and JAX transformation modules are implementation details and are not
part of the stable integration API.
"""

__all__ = ["DynamicsTerms", "Kinematics", "WarpEvaluator"]


def __getattr__(name):
    """Load the native evaluator only when requested.

    Args:
        name: Public attribute to resolve.

    Returns:
        The evaluator or one of its output types.
    """
    if name not in __all__:
        raise AttributeError(name)
    from . import evaluator

    value = getattr(evaluator, name)
    globals()[name] = value
    return value


def __dir__():
    """Advertise native operations without importing Warp.

    Returns:
        Sorted module attributes and lazily loaded names.
    """
    return sorted(set(globals()).union(__all__))
