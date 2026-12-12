"""Accuracy and smooth transitions of the optimized ellipse calculation."""

import jax
import jax.numpy as jnp
import numpy as np

from soromox.systems.components.cross_sections import (
    elliptical_shear_areas,
    elliptical_torsion,
)

jax.config.update("jax_enable_x64", True)

# Full 64+64-mode, 256-node reference: nu=0,0.3,0.5 in each direction,
# followed by J/(a*b)^2. These include nearly touching cavities and thin walls.
FIXTURES = [
    (
        [1.0, 0.01, 0.01],
        [
            0.85689807807881,
            0.85689807807881,
            0.8861260409922754,
            0.8861260409922754,
            0.8997661075928465,
            0.8997661075928465,
            1.5707963110869332,
        ],
    ),
    (
        [1.0, 0.99, 0.99],
        [
            0.5000210430625566,
            0.5000210430625566,
            0.5306337559403969,
            0.5306337559403969,
            0.5454762493237904,
            0.5454762493237904,
            0.06189564275306275,
        ],
    ),
    (
        [2.0, 0.01, 0.01],
        [
            0.88622638537234,
            0.8071982999783208,
            0.9073476591259781,
            0.82745982656058,
            0.9170615087674625,
            0.836795132434229,
            1.2566370488695453,
        ],
    ),
    (
        [5.0, 0.01, 0.01],
        [
            0.8975533947986138,
            0.7624128835488448,
            0.9143696919378365,
            0.611459943048874,
            0.922047564255016,
            0.562005072642953,
            0.6041524273411256,
        ],
    ),
    (
        [5.0, 0.01, 0.99],
        [
            0.3997644341503313,
            0.7609855162937262,
            0.4032971170754033,
            0.609720088002703,
            0.40488731858716337,
            0.5602269731362686,
            0.5197450081822237,
        ],
    ),
    (
        [5.0, 0.99, 0.99],
        [
            0.6579231095789932,
            0.07144701078408182,
            0.6722110349364538,
            0.08471107810076679,
            0.6787623617600989,
            0.09232922467762814,
            0.023806016443491007,
        ],
    ),
    (
        [2.7874823175605354, 0.034882165398448704, 0.2629047826305032],
        [
            0.851323111577131,
            0.7702892071958602,
            0.869226726757096,
            0.7612711901514952,
            0.877427885635005,
            0.7573306094045191,
            0.9972320611725565,
        ],
    ),
    (
        [1.75, 0.9999364312267658, 0.9999],
        [
            0.6684810773413469,
            0.29617160483247373,
            0.6942768916733651,
            0.32396900592584926,
            0.706391888640307,
            0.33807119135698505,
            0.0004577494916676342,
        ],
    ),
    (
        [3.643289207909653, 0.4942611903883517, 0.6950938891619444],
        [
            0.6055255637668339,
            0.25655968484123187,
            0.6183674017673221,
            0.2881850181406994,
            0.624251388751794,
            0.30488842731048915,
            0.6633275320172114,
        ],
    ),
]


def test_ellipse_approximation_accuracy():
    """Keep both shear directions and torsion within the 0.1% reference budget.

    Returns:
        None. The independently computed full-solver fixtures must agree.
    """
    parameters = np.array([x[0] for x in FIXTURES])
    expected = np.array([x[1] for x in FIXTURES])
    outer = jnp.array(np.c_[parameters[:, 0], np.ones(len(parameters))])
    inner = outer * parameters[:, 1:]
    area = jnp.pi * (jnp.prod(outer, axis=1) - jnp.prod(inner, axis=1))
    shear = [
        elliptical_shear_areas(outer, inner, nu) / area[:, None]
        for nu in [0.0, 0.3, 0.5]
    ]
    torsion = elliptical_torsion(outer, inner) / jnp.prod(outer, axis=1) ** 2
    actual = np.concatenate(
        [*map(np.asarray, shear), np.asarray(torsion)[:, None]], axis=1
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-3)


def test_mixed_ellipse_batch_derivatives():
    """Check derivatives through both approximation transitions and mixed batches.

    Returns:
        None. Autodiff must remain finite and agree with central differences.
    """
    outer = jnp.array([[1.55, 1.0], [1.85, 1.0], [2.0, 1.0], [5.1, 1.0], [2.0, 1.0]])
    inner = outer * jnp.array(
        [[0.99, 0.9845], [0.98, 0.963], [0.4, 0.7], [0.4, 0.7], [0.0075, 0.6]]
    )

    def objective(x):
        """Return a scalar sectional objective for independent cavity axes.

        Args:
            x: Cavity semiaxes of the mixed section batch.

        Returns:
            Sum of effective shear areas and torsion constants.
        """
        return jnp.sum(elliptical_shear_areas(outer, x, 0.3)) + jnp.sum(
            elliptical_torsion(outer, x)
        )

    fn = jax.jit(objective)
    gradient = np.asarray(jax.jit(jax.grad(objective))(inner))
    step = 1e-6
    numerical = np.zeros(inner.shape)
    for index in np.ndindex(inner.shape):
        delta = jnp.zeros_like(inner).at[index].set(step)
        numerical[index] = (float(fn(inner + delta)) - float(fn(inner - delta))) / (
            2 * step
        )
    np.testing.assert_allclose(gradient, numerical, rtol=3e-5, atol=3e-7)


def test_spline_limit_restrictions():
    """Compare precomputed limit corrections with full cubic spline evaluation.

    Returns:
        None. Both restrictions must agree at knots, endpoints and interior points.
    """
    from scipy.interpolate import NdBSpline

    from soromox.systems.components import _ellipse_surrogate as spline

    knots = spline.KNOTS
    reference = NdBSpline((knots,) * 3, spline.COEFFICIENTS, (3, 3, 3))
    mean = np.r_[knots[3:-3], np.linspace(-0.997, 0.997, 53)]
    aspect = np.linspace(1.0, -1.0, len(mean))
    points = np.column_stack((aspect, mean, mean))
    circle = points.copy()
    circle[:, 0] = 0.0
    logs, shear, torsion = jax.vmap(spline._evaluate)(
        jnp.array(points), jnp.array(mean)
    )
    np.testing.assert_allclose(logs, reference(points), rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(shear, reference(circle)[:, :4], rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(torsion, reference(points)[:, 4], rtol=2e-13, atol=2e-14)


def test_similar_sections_have_independent_derivatives():
    """Perturb every dimension and material in a batch of scaled copies.

    Returns:
        None. Forward derivatives must match independent finite differences.
    """
    from soromox.systems.components.cross_sections import hollow_ellipse_properties

    scale = np.linspace(0.9, 1.1, 35)[:, None]
    inputs = (scale * [2.0, 1.0], scale * [0.8, 0.7], np.full(len(scale), 0.3))
    rng = np.random.default_rng(4137)
    directions = tuple(rng.normal(size=x.shape) for x in inputs)
    result, derivative = jax.jvp(hollow_ellipse_properties, inputs, directions)
    powers = scale ** np.array([2, 2, 4])
    np.testing.assert_allclose(result, result[17] * powers, rtol=2e-13)
    step = 1e-6
    plus = tuple(x + step * v for x, v in zip(inputs, directions, strict=True))
    minus = tuple(x - step * v for x, v in zip(inputs, directions, strict=True))
    difference = hollow_ellipse_properties(*plus) - hollow_ellipse_properties(*minus)
    np.testing.assert_allclose(
        derivative, difference / (2 * step), rtol=2e-7, atol=1e-8
    )


def test_tapered_spline_blocks_match_independent_values_and_gradients():
    """Cover a shared stencil, a mixed block, and a partial final block."""
    from soromox.systems.components import _ellipse_surrogate as spline

    t = jnp.linspace(0.0, 1.0, 275)
    aspect = jnp.where(t < 0.5, 1.52 + 0.001 * t, 1.5 + t)
    outer = jnp.stack((aspect, jnp.ones_like(t)), axis=-1)
    inner = outer * jnp.stack((0.42 + 0.002 * t, 0.72 - 0.002 * t), axis=-1)
    args = (outer, inner, 0.2 + 0.1 * t)
    rng = np.random.default_rng(42)
    directions = tuple(jnp.asarray(rng.normal(size=x.shape)) for x in args)
    reference = jax.vmap(spline.values)
    actual = jax.jit(spline.batch_values)
    for left, right in zip(
        jax.tree.leaves(jax.jvp(actual, args, directions)),
        jax.tree.leaves(jax.jvp(reference, args, directions)),
        strict=True,
    ):
        np.testing.assert_allclose(left, right, rtol=2e-12, atol=2e-13)
    for left, right in zip(actual(*args), reference(*args), strict=True):
        np.testing.assert_allclose(left, right, rtol=2e-13, atol=2e-14)
