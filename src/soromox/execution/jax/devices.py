"""Select native devices and scheduling resources for JAX."""

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from ..devices import parse_device


def select_device(device: str | Mesh | None, dtype: str) -> jax.Device | NamedSharding:
    """Select local devices without changing global JAX settings.

    Args:
        device: Platform and optional local index or a one-dimensional local mesh.
        dtype: Required floating point precision.

    Returns:
        The selected device or replicated placement across the mesh.
    """
    if dtype == "float64" and not jax.config.x64_enabled:
        raise ValueError("Enable jax_enable_x64 before preparing float64")
    if isinstance(device, Mesh):
        if device.axis_names != ("world",):
            raise ValueError("Expected a local JAX mesh with one 'world' axis")
        if len(set(device.devices.flat)) != device.size or any(
            item.process_index != jax.process_index() for item in device.devices.flat
        ):
            raise ValueError("Expected distinct local JAX devices")
        # Keep automatic sharding outside explicitly partitioned world operations.
        mesh = Mesh(
            device.devices, device.axis_names, axis_types=(jax.sharding.AxisType.Auto,)
        )
        return NamedSharding(mesh, PartitionSpec())
    if device is None:
        return jax.local_devices()[0]
    platform, index = parse_device(device)
    devices = jax.local_devices(backend="gpu" if platform == "cuda" else platform)
    if index is not None and index >= len(devices):
        raise ValueError(f"Unknown JAX device {device}")
    return devices[index or 0]


def configure_workers(
    device: jax.Device | NamedSharding, num_worlds: int, num_threads: int | None
) -> tuple[None, None]:
    """Resolve the runtime's CPU concurrency.

    Args:
        device: Selected device.
        num_worlds: Number of independent worlds.
        num_threads: Requested Warp CPU worker limit.

    Returns:
        Worker count and executor, or two absent values for backend scheduling.
    """
    if num_threads is not None:
        raise ValueError("num_threads requires Warp on CPU")
    return None, None


def primary_device(device: jax.Device | NamedSharding) -> jax.Device:
    """Locate the first device for platform checks and imports.

    Args:
        device: Runtime placement.

    Returns:
        First local device in mesh order or the selected device.
    """
    return device.mesh.devices.flat[0] if isinstance(device, NamedSharding) else device
