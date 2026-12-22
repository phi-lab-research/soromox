# From rod strain to generalized coordinates

The reference coordinate $s$ measures distance along the undeformed
backbone, from $0$ to $L$ in meters. At each cross section, a Cosserat rod
has six material strain components

$$
\xi = (\kappa_x,\kappa_y,\kappa_z,\sigma_x,\sigma_y,\sigma_z)^T.
$$

The first three describe twist and bending in radians per meter. The
last three describe the dimensionless tangent in material axes. A straight,
unsheared rod along its local x axis has reference strain
$\xi_0 = (0,0,0,1,0,0)^T$.

## Geometric variable strain

A geometric variable strain (GVS) model uses a finite set of coordinates
$q_\ell$ for one link. For a fixed basis $B$, its strain field is

$$
\xi(s,q_\ell) = \xi_0(s) + B(s) q_\ell.
$$

A column of $B$ selects both a strain component and how that component
varies along the rod. In a Legendre basis of degree $p$, split the link
into $c$ equal cells of length $h=L/c$. In cell $i$, count from zero
and set $u=s-ih$. The increment in each selected component $j$ is

$$
\Delta \xi_j(s) = \sum_{k=0}^{p} q_{ijk} P_k(2u/h-1).
$$

The coefficients are independent in each cell. With $m$ active components
the link has $c m (p+1)$ coordinates. For one cell and degree one, the first
coefficient gives the mean increment. The second gives half the difference
between the tip and base increments.

## When is strain piecewise constant?

Since $P_0=1$, degree zero gives a constant **increment** per cell. If the
reference strain is also constant within each cell, the total strain is
piecewise constant (PCS). Separate cells allow the strain to jump while
the rod pose stays continuous. A physical joint between links can add its
own motion and mounting offsets.

## Rigid and planar choices

An empty basis fixes the entire reference shape, even if it is curved.
There are zero strain coordinates. An incoming joint can still move the
link. A single active degree zero mode allows the shape to change.

A local xy restriction allows only $\kappa_z$, $\sigma_x$ and $\sigma_y$
in both the reference strain and the basis. This restriction is independent
of the polynomial degree and the motion of the parent frame. A spatial
floating base can carry a locally planar link.

## Integrating along the rod

For a normalized node fraction $f_a$ and weight $w_a$, integration of a
distributed quantity $g$ uses

$$
\int_0^L g(s)\,ds \approx L \sum_a w_a g(L f_a),
\qquad \sum_a w_a = 1.
$$

Refining the quadrature changes the samples of the same field. Increasing
the number of strain cells changes the field that the model can represent.
The [spatial discretization guide](../user-guide/modeling/spatial-discretization.md)
shows both choices on a hinged rod.
