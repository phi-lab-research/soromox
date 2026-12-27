# Spatial discretization

Use these choices with [ModelSpec.build](specifications.md#soromox.model.ModelSpec.build).
Read the resolved GVS choice from [LinkLayout.spatial_discretization](layouts.md#soromox.model.LinkLayout.spatial_discretization).
The link's `quadrature` field holds its integration grid.
See the [worked example](../../user-guide/modeling/spatial-discretization.md)
for the distinction between cells and integration intervals.

::: soromox.model.GVS

`StrainBasis` defines the mode count, component order and sampling interface.
Native motion and dynamics support `LegendreBasis` and `PolynomialBasis`.
For other functions, use `PolynomialBasis.interpolate` to choose an explicit
polynomial approximation before building the model.

::: soromox.model.StrainBasis

::: soromox.model.LegendreBasis

::: soromox.model.PolynomialBasis

::: soromox.model.GaussLegendre
