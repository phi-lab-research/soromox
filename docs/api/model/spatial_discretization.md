# Spatial discretization

Use these choices with [ModelSpec.build](specifications.md#soromox.model.ModelSpec.build).
Read the resolved GVS choice from [LinkLayout.spatial_discretization](layouts.md#soromox.model.LinkLayout.spatial_discretization).
The link's `quadrature` field holds its integration grid.
See the [worked example](../../user-guide/modeling/spatial-discretization.md)
for the distinction between cells and integration intervals.

::: soromox.model.GVS

## Custom strain modes

`StrainBasis` defines the mode count, component order and sampling interface.
For a custom family, implement `num_modes` and `sample`. The sampler takes
a vector of local cell coordinates in `[-1, 1]` and returns one row per
point and one column per mode. For example, this mode peaks at the middle
of each cell.

```python
import numpy as np
import soromox.model as smx


class CosineBasis(smx.StrainBasis):
    @property
    def num_modes(self) -> int:
        return 1

    def sample(self, coordinates: np.ndarray) -> np.ndarray:
        return np.cos(coordinates[:, None])


basis = CosineBasis(strain_components=("kappa_z",))
choice = smx.GVS(basis=basis)
```

JAX and Warp use the sampled values directly for motion, elastic forces and
tendon projection. Use fractional frames for these modes. A frame in meters
moves through the basis when link length changes. Such queries raise
`UnsupportedQueryError` for custom families. Use `PolynomialBasis.interpolate`
if a polynomial approximation is appropriate. The built-in polynomial
families can evaluate those moving sample locations on the device.

## Basis and quadrature reference

::: soromox.model.StrainBasis

::: soromox.model.LegendreBasis

::: soromox.model.PolynomialBasis

::: soromox.model.GaussLegendre
