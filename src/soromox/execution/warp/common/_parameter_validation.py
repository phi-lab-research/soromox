"""Array bindings and scalar checks for Warp parameter validation."""

from operator import attrgetter

import warp as wp


@wp.func
def scalar_status(value: wp.float64, index: int, nonnegative: bool) -> int:
    """Encode finiteness and sign failures for one physical scalar.

    Args:
        value: Physical value to inspect.
        index: Parameter index from 0 through 7.
        nonnegative: Whether zero is valid.

    Returns:
        Bits 0 through 7 flag nonfinite values. Bits 8 through 15 flag sign errors.
    """
    status = 0
    if not wp.isfinite(value):
        status = status | (1 << index)
    if value < wp.float64(0.0) or (not nonnegative and value == wp.float64(0.0)):
        status = status | (1 << (index + 8))
    return status


_array_contract = attrgetter("shape", "dtype", "device")


class ParameterBindings:
    """Check named FP64 arrays before updating a batch of Warp descriptors."""

    def __init__(self, parameters, names, shapes, device):
        """Cache the array references and the expected shape of each field.

        Args:
            parameters: Objects with named Warp arrays on the same device.
            names: Field names in descriptor order.
            shapes: One mapping of field names to expected shapes per object.
            device: Expected Warp device.

        Returns:
            None. Caches the original arrays and their expected contracts.
        """
        self.parameters = parameters
        self.names = names
        self._leaves = (
            attrgetter(*names) if len(names) > 1 else lambda p: (getattr(p, names[0]),)
        )
        self.arrays = [self._leaves(p) for p in parameters]
        self._contracts = [
            tuple((shape[name], wp.float64, device) for name in names)
            for shape in shapes
        ]

    def update(self, frames, descriptors):
        """Upload replacements only after every array passes its checks.

        Args:
            frames: Host descriptors in parameter order.
            descriptors: Device array of the same descriptors.

        Returns:
            None. Rebinds descriptors whose input arrays were replaced.

        Raises:
            ValueError: If a field changes shape, precision or device.
        """
        updates = []
        for i, p in enumerate(self.parameters):
            values = self._leaves(p)
            contracts = tuple(map(_array_contract, values))
            if contracts != self._contracts[i]:
                for name, actual, expected in zip(
                    self.names, contracts, self._contracts[i], strict=True
                ):
                    if actual != expected:
                        raise ValueError(
                            f"{name} must preserve its FP64 shape and device"
                        )
            if values != self.arrays[i]:
                updates.append((i, values))
        if updates:
            for i, values in updates:
                for name, value, previous in zip(
                    self.names, values, self.arrays[i], strict=True
                ):
                    if value is not previous:
                        setattr(frames[i], name, value)
                self.arrays[i] = values
            descriptors.assign(frames)
