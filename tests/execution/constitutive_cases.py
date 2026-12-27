"""Checks for varying geometry, material properties and system matrices."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.status import OPERATION_IDS, StatusCode
from tests.cases.mechanisms import compliant_arm


def check_constitutive_terms(
    backend: str, device: str, host: Callable[[Any], np.ndarray]
) -> None:
    """Compare tube energies with independent polynomial integrals.

    Args:
        backend: Numerical backend to prepare.
        device: Target device.
        host: Convert native results to NumPy for comparison.

    Returns:
        None. Check energy, sampled strain and system matrices.
    """
    tube = sm.LinkSpec(
        "tube",
        length=0.2,
        density=1000.0,
        cross_section=sm.CrossSectionProfile(
            (0.0, 1.0),
            tuple(
                sm.CrossSection("circular", (r,), inner_dimensions=(0.003,))
                for r in [0.01, 0.02]
            ),
        ),
        material=sm.MaterialProfile(
            (0.0, 1.0), tuple(sm.IsotropicMaterial(x, 0.3) for x in [1.0e6, 2.0e6])
        ),
    )
    model = sm.ModelSpec(tube, gravity=(-9.81, 0.0, 0.0)).build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("sigma_x",))
    )
    run = model.prepare(backend=backend, device=device, dtype="float64")
    params = run.parameters()
    with pytest.raises(TypeError, match="Parameters and State"):
        run.stiffness_matrix(params, None)
    with pytest.raises(ValueError, match="errors"):
        run.strain(params, run.state(params), tube.tip, errors="ignore")
    state = run.state(
        params, q=run._ops.array(run, [[0.2]]), v=run._ops.array(run, [[0.1]])
    )
    points, weights = np.polynomial.legendre.leggauss(12)
    f = (points + 1) / 2
    da = 0.1 * weights * np.pi * ((0.01 * (1 + f)) ** 2 - 0.003**2)
    k = da @ (1.0e6 * (1 + f))
    g = 1000 * 9.81 * (da @ (0.2 * f))
    m = 1000 * da @ (0.2 * f) ** 2
    strain = run.strain(params, state, tube.frame(fraction=[[0.1, 0.9]]))
    np.testing.assert_allclose(host(strain)[0, :, 3], 1.2)
    invalid = run.state(params, q=run._ops.array(run, [[np.nan]]))
    _, diagnostics = run.strain(params, invalid, tube.tip, errors="return")
    assert host(diagnostics.code)[0] == StatusCode.INVALID_INPUT
    assert host(diagnostics.operation)[0] == OPERATION_IDS["strain"]
    np.testing.assert_allclose(host(run.stiffness_matrix(params, state)), k)
    elastic = 0.5 * 0.2**2 * k
    gravitational = 1.2 * g
    kinetic = 0.5 * 0.1**2 * m
    for query, expected in (
        (run.elastic_energy, elastic),
        (run.gravitational_energy, gravitational),
        (run.kinetic_energy, kinetic),
        (run.potential_energy, elastic + gravitational),
        (run.total_energy, elastic + gravitational + kinetic),
    ):
        np.testing.assert_allclose(host(query(params, state)), expected)
    _, gradient = run.query("potential_energy", wrt=("state",)).vjp(
        params, state, seed=run._ops.array(run, [1.0])
    )
    np.testing.assert_allclose(host(gradient.state.q), k * 0.2 + g)
    run = (
        compliant_arm().build().prepare(backend=backend, device=device, dtype="float64")
    )
    params = run.parameters()
    state = run.state(
        params,
        q=run._ops.array(run, [[0.1, 0.2]]),
        v=run._ops.array(run, [[0.5, -0.3]]),
    )
    terms = run.dynamics_terms(params, state)
    velocity = host(state.v)
    np.testing.assert_allclose(
        host(run.kinetic_energy(params, state)),
        0.5 * np.einsum("wi,wij,wj->w", velocity, host(terms.inertia_matrix), velocity),
    )
    for name, expected in (
        ("coriolis", terms.coriolis_force),
        ("damping", run.damping_force(params, state)),
    ):
        matrix = host(run.query(name + "_matrix")(params, state))[0]
        np.testing.assert_allclose(
            matrix @ host(state.v)[0], host(expected)[0], atol=1.0e-10
        )
    np.testing.assert_allclose(
        host(run.elastic_force(params, state)) + host(run.damping_force(params, state)),
        host(terms.passive_force),
    )
