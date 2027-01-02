"""Checks for varying geometry, material properties and system matrices."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import soromox as smx
from soromox import model as sm
from soromox.execution import UnsupportedQueryError
from soromox.execution.status import OPERATION_IDS, StatusCode
from soromox.model import presets
from tests.cases.mechanisms import (
    CosineBasis,
    Flexor,
    compliant_arm,
    filtered_flexor,
    hinged_rod,
)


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


def check_static_balance(
    backend: str, device: str, host: Callable[[Any], np.ndarray]
) -> None:
    """Verify held effort and a custom axial field against analytic integrals.

    Args:
        backend: Backend name.
        device: Execution device.
        host: Copy native values for comparison.
    """
    model = presets.pendulum(lengths=(0.4,), masses=(2.0,)).build()
    run = model.prepare(backend=backend, device=device, dtype="float64")
    params = run.parameters()
    state = run.state(params)
    hold = run.static_residual(params, state)
    np.testing.assert_allclose(host(hold), 2 * 9.81 * 0.2)
    np.testing.assert_allclose(
        host(run.forward_dynamics(params, state, external_force=hold)), 0.0, atol=1e-10
    )
    with pytest.raises(UnsupportedQueryError):
        run.query("inverse_kinematics")
    basis = sm.PolynomialBasis(
        order=1,
        name="endpoints",
        strain_components=("sigma_x",),
        coefficients=((0.5, -0.5), (0.5, 0.5)),
    )
    spec = sm.ModelSpec(
        sm.LinkSpec(
            "axial_rod",
            length=0.2,
            density=1000.0,
            strain_plane="xy",
            cross_section=sm.CrossSection.circular(radius=0.01),
            material=sm.IsotropicMaterial(1e6, 0.3),
        ),
        gravity=(0, -9.81, 0),
    )
    model = spec.build(spatial_discretization=sm.GVS(basis=basis))
    run = model.prepare(backend=backend, device=device, dtype="float64")
    params = run.parameters()
    state = run.state(
        params, q=run._ops.array(run, [[0.1, 0.3]]), v=run._ops.array(run, [[0.1, 0.2]])
    )
    np.testing.assert_allclose(
        host(run.forward_kinematics(params, state, spec.root.tip))[0, 0, 3], 0.24
    )
    np.testing.assert_allclose(
        host(run.strain(params, state, spec.root.frame(fraction=[[0.0, 0.5, 1.0]])))[
            0, :, 3
        ],
        [1.1, 1.2, 1.3],
    )
    stiffness = 1e6 * np.pi * 0.01**2 * 0.2 * np.array([[2.0, 1.0], [1.0, 2.0]]) / 6
    np.testing.assert_allclose(
        host(run.static_residual(params, state)), [[0.1, 0.3]] @ stiffness
    )
    _, grad = run.query("static_residual", wrt=("state",)).vjp(
        params, state, seed=run._ops.array(run, [[1.0, 0.0]])
    )
    np.testing.assert_allclose(host(grad.state.q), stiffness[:1])

    # A constant bend specified in radians keeps its orientation as length changes.
    rod = filtered_flexor()
    modes = sm.PolynomialBasis(
        name="reduced",
        order=2,
        strain_components=("kappa_z", "sigma_x"),
        coefficients=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        mode_counts=(1, 2),
        normalize_rotation=True,
    )
    model = rod.build(spatial_discretization=sm.GVS(basis=modes))
    run = model.prepare(backend=backend, device=device, num_worlds=2, dtype="float64")
    lengths = run._ops.array(run, [0.2, 0.4])
    params = run.parameters().at[rod.root].set(length=lengths)
    state = run.state(params, q=run._ops.array(run, [[0.1, 0.0, 0.0]]))
    target = rod.root.tip
    np.testing.assert_allclose(
        host(run.strain(params, state, target))[:, 2], [0.5, 0.25]
    )
    np.testing.assert_allclose(
        host(run.forward_kinematics(params, state, target))[:, 1, 0], np.sin(0.1)
    )
    moment = host(run.actuation_matrix(params, state))[:, 0, 0]
    np.testing.assert_allclose(moment[0], moment[1])
    assert abs(moment[0]) > 0
    ref = model.parameters[rod.root].length
    _, delta = run.query("strain", wrt=(ref,)).jvp(
        params, state, target, tangents={"params": params.tangent({ref: lengths})}
    )
    np.testing.assert_allclose(host(delta)[:, 2], [-0.5, -0.25])


def check_custom_modes(
    backend: str, device: str, host: Callable[[Any], np.ndarray]
) -> None:
    """Compare a nonpolynomial axial mode with its closed form integrals.

    Args:
        backend: Native implementation.
        device: Selected device.
        host: Convert the result to NumPy.

    Returns:
        None. Check geometry, tendon projection, elasticity and derivatives.
    """
    case = Flexor()
    spec = filtered_flexor()
    choice = sm.GVS(
        basis=CosineBasis(strain_components=("sigma_x",)),
        quadrature=sm.GaussLegendre(points=6, intervals=2),
    )
    model = spec.build(spatial_discretization=choice)
    run = model.prepare(backend=backend, device=device, dtype="float64", num_worlds=2)
    params = run.parameters()
    state = run.state(params, q=run._ops.array(run, [[0.1], [0.2]]))
    fractions = np.array([0.25, 0.75])
    target = spec.root.frame(fraction=tuple(fractions))
    weights = 0.5 * (np.sin(2 * fractions - 1) + np.sin(1.0))
    poses = host(run.forward_kinematics(params, state, target))
    np.testing.assert_allclose(
        poses[:, 0, 3], case.length * (fractions + weights * [0.1, 0.2]), rtol=1e-7
    )
    jacobian = host(run.jacobian(params, state, target))
    np.testing.assert_allclose(jacobian[:, 3, 0], case.length * weights, rtol=1e-6)
    stiffness = (
        case.young_modulus
        * case.width
        * case.height
        * case.length
        * (0.5 + np.sin(2.0) / 4)
    )
    np.testing.assert_allclose(
        host(run.stiffness_matrix(params, state)), stiffness, rtol=1e-8
    )
    np.testing.assert_allclose(
        np.abs(host(run.actuation_matrix(params, state))),
        case.length * np.sin(1.0),
        rtol=1e-8,
    )
    _, grad = run.query("elastic_energy", wrt=("state",)).vjp(
        params, state, seed=run._ops.array(run, [1.0, 1.0])
    )
    np.testing.assert_allclose(
        host(grad.state.q)[:, 0], stiffness * np.array([0.1, 0.2]), rtol=1e-8
    )
    mass = host(run.inertia_matrix(params, state))[:, 0, 0]
    assert np.all(mass > 0)
    acceleration = host(run.forward_dynamics(params, state))[:, 0]
    np.testing.assert_allclose(
        mass * acceleration, -stiffness * np.array([0.1, 0.2]), rtol=1e-7
    )


def check_mixed_modes(
    backend: str, device: str, host: Callable[[Any], np.ndarray]
) -> None:
    """Integrate a normalized bending ramp followed by an axial cosine mode.

    Args:
        backend: Native implementation.
        device: Execution device.
        host: Convert native results to NumPy.

    Returns:
        None. Check tip rotation, extension, energy and sensitivity to length.
    """
    proximal, distal = hinged_rod().links
    spec = sm.ModelSpec(proximal).attach(distal, parent=proximal.tip)
    ramp = sm.PolynomialBasis(
        order=1,
        name="ramp",
        coefficients=((0.5, 0.5),),
        strain_components=("kappa_z",),
        normalize_rotation=True,
    )
    model = spec.build(
        spatial_discretization={
            proximal: sm.GVS(basis=ramp),
            distal: sm.GVS(
                basis=CosineBasis(strain_components=("sigma_x",)),
                # Resolve the axial cosine integral to the analytical tolerance.
                quadrature=sm.GaussLegendre(points=8),
            ),
        }
    )
    run = model.prepare(backend=backend, device=device, dtype="float64", num_worlds=2)
    lengths = np.array([0.15, 0.25])
    params = run.parameters().at[proximal].set(length=run._ops.array(run, lengths))
    q = np.array([[0.3, 0.1], [-0.1, 0.2]])
    state = run.state(params, q=run._ops.array(run, q))
    tip = host(run.forward_kinematics(params, state, distal.tip))
    base = host(run.forward_kinematics(params, state, proximal.tip))
    angle = q[:, 0] / 2
    np.testing.assert_allclose(tip[:, 1, 0], np.sin(angle), atol=1e-9)
    extension = np.linalg.norm(tip[:, :3, 3] - base[:, :3, 3], axis=1)
    np.testing.assert_allclose(
        extension, distal.length * (1 + q[:, 1] * np.sin(1.0)), rtol=1e-6
    )
    stiffness = host(run.stiffness_matrix(params, state))
    operation = run.query(
        "elastic_energy", wrt=("state", model.parameters[proximal].length)
    )
    energy, grad = operation.vjp(params, state, seed=run._ops.array(run, [1.0, 1.0]))
    force = np.einsum("wij,wj->wi", stiffness, q)
    np.testing.assert_allclose(host(energy), 0.5 * np.sum(q * force, axis=1))
    np.testing.assert_allclose(host(grad.state.q), force)
    np.testing.assert_allclose(
        host(grad.params[proximal].length), -0.5 * q[:, 0] * force[:, 0] / lengths
    )


def check_sectional_laws(
    backend: str, device: str, host: Callable[[Any], np.ndarray]
) -> None:
    """Check shear, twist and geometric inertia independently.

    Args:
        backend: Numerical backend.
        device: Target CPU or GPU.
        host: Convert results to NumPy.
    """

    def matrices(
        section: sm.CrossSection, law: sm.RodConstitutiveLaw | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return integrated stiffness and inertia for one constant strain rod.

        Args:
            section: Geometry in material axes.
            law: Optional calibrated coefficients.

        Returns:
            Generalized stiffness and inertia.
        """
        link = sm.LinkSpec(
            "rod",
            length=0.3,
            density=1000,
            cross_section=section,
            material=sm.IsotropicMaterial(2.8e6, shear_modulus=1.0e6),
            constitutive_law=law,
        )
        model = sm.ModelSpec(link).build(
            spatial_discretization=sm.GVS.legendre(order=0)
        )
        run = model.prepare(backend=backend, device=device, dtype="float64")
        params = run.parameters()
        state = run.state(params)
        return host(run.stiffness_matrix(params, state))[0], host(
            run.inertia_matrix(params, state)
        )[0]

    circle = sm.CrossSection.circular(radius=0.02, wall_thickness=0.01)
    area = np.pi * 0.0003
    factor = 6 * 1.4 * 1.25**2 / (9.4 * 1.25**2 + 24.8 * 0.25)
    stiffness, _ = matrices(circle)
    np.testing.assert_allclose(stiffness.diagonal()[4:], 0.3e6 * area * factor)
    ellipse = sm.CrossSection.elliptical(
        semi_major=0.02, semi_minor=0.02, inner_semiaxes=(0.01, 0.01)
    )
    np.testing.assert_allclose(matrices(ellipse)[0], stiffness, atol=1.0e-11)
    rectangle = sm.CrossSection.rectangular(height=0.04, width=0.02, angle=np.pi / 4)
    stiffness, mass = matrices(rectangle)
    np.testing.assert_allclose(stiffness.diagonal()[4:], 0.3e6 * 0.0008 * 5 / 6)
    law = sm.RodConstitutiveLaw(shear_correction=(0.8, 0.6), torsion_constant=2.0e-8)
    calibrated, same_mass = matrices(rectangle, law)
    np.testing.assert_allclose(
        calibrated[4:, 4:], 240 * np.array([[0.7, 0.1], [0.1, 0.7]])
    )
    np.testing.assert_allclose(calibrated[0, 0], 0.3e6 * 2.0e-8)
    np.testing.assert_allclose(mass, same_mass)
    uniform, _ = matrices(
        rectangle,
        sm.RodConstitutiveLaw(transverse_shear="uniform", torsion="polar_moment"),
    )
    np.testing.assert_allclose(uniform[0, 0], 0.3e6 * 0.0008 * (0.04**2 + 0.02**2) / 12)
    np.testing.assert_allclose(uniform.diagonal()[4:], 240)
    box = sm.CrossSection.rectangular(height=0.04, width=0.02, wall_thickness=0.002)
    stiffness, _ = matrices(box)
    perimeter = 2 * (0.038 + 0.018)
    np.testing.assert_allclose(
        stiffness[0, 0],
        0.3e6
        * (4 * (0.038 * 0.018) ** 2 * 0.002 / perimeter + perimeter * 0.002**3 / 3),
    )
    assert stiffness[4, 4] != stiffness[5, 5]


def check_passive_materials(
    backend: str, device: str, host: Callable[[Any], np.ndarray]
) -> None:
    """Compare both solvers with projected coupled matrices and a viscous tube.

    Args:
        backend: Backend to exercise.
        device: CPU or CUDA device.
        host: Convert native arrays to NumPy.
    """

    k = np.diag([0.02, 0.03, 0.05, 40.0, 50.0, 60.0])
    k[2, 3] = k[3, 2] = 0.4
    d = k * 0.02
    d[2, 3] = d[3, 2] = -0.01
    material = sm.MaterialProfile(
        (0.0, 1.0),
        (sm.SectionalLinearMaterial(k, d), sm.SectionalLinearMaterial(3 * k, 2 * d)),
    )
    section = sm.CrossSection.rectangular(height=0.04, width=0.02, angle=0.4)
    link = sm.LinkSpec(
        "rod", length=0.2, density=1020, cross_section=section, material=material
    )
    model = sm.ModelSpec(link).build(
        spatial_discretization=sm.GVS.legendre(
            order=0, strain_components=("kappa_z", "sigma_x")
        )
    )
    q, v = np.array([0.2, 0.03]), np.array([0.5, -0.15])
    expected_k, expected_d = 0.4 * k[2:4, 2:4], 0.3 * d[2:4, 2:4]
    for solver in ("dense", "recursive"):
        run = model.prepare(
            backend=backend,
            device=device,
            dtype="float64",
            forward_dynamics_solver=solver,
        )
        params = run.parameters()
        state = run.state(
            params, q=run.import_arrays(q[None]), v=run.import_arrays(v[None])
        )
        terms = run.dynamics_terms(params, state)
        np.testing.assert_allclose(
            host(run.stiffness_matrix(params, state))[0], expected_k
        )
        np.testing.assert_allclose(
            host(run.damping_matrix(params, state))[0], expected_d
        )
        np.testing.assert_allclose(
            host(terms.passive_force)[0], expected_k @ q + expected_d @ v
        )
        np.testing.assert_allclose(
            host(run.damping_force(params, state))[0], expected_d @ v
        )
        np.testing.assert_allclose(
            host(run.elastic_energy(params, state)), 0.5 * q @ expected_k @ q
        )
        h = 0.002
        stepper = run.integrator(smx.LinearlyImplicitEuler(), dt=h)
        step = stepper.step(params, state)
        force = -sum(
            host(field)[0]
            for field in (
                terms.coriolis_force,
                terms.gravity_force,
                terms.passive_force,
            )
        )
        reference = v + np.linalg.solve(
            host(terms.inertia_matrix)[0] + h * expected_d + h * h * expected_k,
            h * (force - h * expected_k @ v),
        )
        np.testing.assert_allclose(host(step.v)[0], reference, rtol=1e-9)
        changed = params.at[link].set(damping=run.import_arrays(np.stack((d, d))[None]))
        np.testing.assert_allclose(
            host(run.damping_matrix(changed, state))[0], 0.2 * d[2:4, 2:4]
        )
        assert not np.allclose(host(stepper.step(changed, state).v)[0], reference)
    _, grad = run.query("elastic_energy", wrt=("state",)).vjp(
        params, state, seed=run.import_arrays(np.ones(1))
    )
    np.testing.assert_allclose(host(grad.state.q)[0], expected_k @ q)

    tube = sm.LinkSpec(
        "tube",
        length=0.2,
        density=1000,
        cross_section=sm.CrossSection.circular(radius=0.01),
        material=sm.IsotropicMaterial(1.0e6, 0.4, viscosity=300.0),
    )
    model = sm.ModelSpec(tube).build(spatial_discretization=sm.GVS.legendre(order=0))
    run = model.prepare(backend=backend, device=device, dtype="float64", num_worlds=2)
    params = (
        run.parameters()
        .at[tube]
        .set(viscosity=run.import_arrays(np.array([0.0, 300.0])))
    )
    state = run.state(params)
    loss = host(run.damping_matrix(params, state))
    np.testing.assert_array_equal(loss[0], 0.0)
    area = np.pi * 1.0e-4
    moment = area * 1.0e-4 / 4
    effective = area * 8.4 / 9.4
    np.testing.assert_allclose(
        loss[1],
        60
        * np.diag([2 * moment, 3 * moment, 3 * moment, 3 * area, effective, effective]),
        atol=1.0e-12,
    )
