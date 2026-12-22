"""Device selection shared by numerical systems and routing."""

import jax

from .config import ExecutionBackend


def select_execution_backend(
    configured: ExecutionBackend,
    *,
    family_name: str,
    warp_cpu_supported: bool,
    warp_supported: bool,
    num_velocities: int,
) -> ExecutionBackend:
    """Resolve an execution preference using the shared device policy.

    Args:
        configured: Effective preference after applying any per-call override.
        family_name: Operation name used in error messages.
        warp_cpu_supported: Whether the implementation supports Warp on CPU.
        warp_supported: Whether the concrete operation is eligible for Warp.
        num_velocities: Number of generalized velocities; zero uses JAX.

    Returns:
        The concrete backend, ``"jax"`` or ``"warp"``. Automatic selection uses
        Warp on GPU when supported, and JAX otherwise.

    Raises:
        ValueError: If the preference is invalid.
        NotImplementedError: If explicit Warp execution is unsupported.
    """
    if configured not in ("auto", "jax", "warp"):
        raise ValueError(
            f"backend must be one of 'auto', 'jax', or 'warp', got {configured!r}."
        )

    device = jax.default_backend()
    selected: ExecutionBackend = configured
    if selected == "auto":
        selected = "warp" if device == "gpu" else "jax"
    warp_device_supported = device == "gpu" or (device == "cpu" and warp_cpu_supported)
    if selected == "warp" and not warp_device_supported:
        if configured == "warp":
            raise NotImplementedError(
                f"The Warp {family_name} executor is not supported "
                f"on the active {device.upper()} device."
            )
        selected = "jax"
    if num_velocities == 0:
        selected = "jax"

    if selected == "warp" and not warp_supported:
        if configured == "warp":
            raise NotImplementedError(
                f"The Warp {family_name} executor is not enabled for this system."
            )
        selected = "jax"
    return selected
