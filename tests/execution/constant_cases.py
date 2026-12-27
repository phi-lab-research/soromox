"""Constant strain reductions and material points across fixed connections."""

from collections.abc import Callable
from typing import Any

import numpy as np

from soromox import model as sm


def rod(name: str, length: float) -> sm.LinkSpec:
    """Describe a uniform rod.

    Args:
        name: Unique link identifier.
        length: Reference length in meters.

    Returns:
        Physical link.
    """
    return sm.LinkSpec(
        name,
        length=length,
        density=1000.0,
        cross_section=sm.CrossSection.circular(radius=0.01),
        material=sm.IsotropicMaterial(1.0e6, 0.3),
    )


def check_constant(
    backend: str, device: str, host: Callable[[Any], np.ndarray]
) -> None:
    """Compare fixed seams with cells and the rigid rod formula.

    Args:
        backend: Numerical backend to prepare.
        device: Target device.
        host: Convert native results to NumPy for comparison.

    Returns:
        None. Verify the tip pose and generalized inertia against the reference models.
    """
    results = []
    a, b = rod("a", 0.1), rod("b", 0.1)
    link = rod("tube", 0.2)
    for spec, tip, cells in [
        (sm.ModelSpec(a).attach(b, parent=a.tip), b.tip, 1),
        (sm.ModelSpec(link), link.tip, 2),
    ]:
        choice = sm.GVS.legendre(order=0, strain_components=("kappa_z",), cells=cells)
        run = spec.build(spatial_discretization=choice).prepare(
            backend=backend, device=device, dtype="float64"
        )
        params = run.parameters()
        state = run.state(params, q=run._ops.array(run, [[2.0, 2.0]]))
        pose = host(run.forward_kinematics(params, state, tip))
        np.testing.assert_allclose(
            pose[0, :2, 3], [np.sin(0.4) / 2, (1 - np.cos(0.4)) / 2], atol=1.0e-12
        )
        results.append(host(run.inertia_matrix(params, state)))
    np.testing.assert_allclose(*results, atol=1.0e-12)
    model = sm.ModelSpec(
        link, root_joint=sm.JointSpec.revolute("pin", axis=(0, 0, 1))
    ).build(spatial_discretization=sm.GVS.rigid())
    run = model.prepare(backend=backend, device=device, dtype="float64")
    params = run.parameters()
    state = run.state(params)
    for length in (0.2, 0.3):
        params = params.at[link].set(length=run._ops.array(run, [length]))
        np.testing.assert_allclose(
            host(run.inertia_matrix(params, state)),
            1000 * np.pi * 0.01**2 * length * (length**2 / 3 + 0.01**2 / 4),
            rtol=1.0e-10,
        )
        samples = host(
            run.forward_kinematics(
                params, state, link.frame(fraction=[[0.0, 0.5, 1.0]])
            )
        )
        np.testing.assert_allclose(samples[0, :, 0, 3], [0.0, length / 2, length])

    # Two welded rigid rods have the same inertia as one longer cylinder.
    spec = sm.ModelSpec(a, root_joint=sm.JointSpec.revolute("pin", axis=(0, 0, 1)))
    model = spec.attach(b, parent=a.tip).build(spatial_discretization=sm.GVS.rigid())
    run = model.prepare(backend=backend, device=device, dtype="float64", num_worlds=2)
    params = run.parameters()
    state = run.state(params, v=run._ops.array(run, [[2.0]]))
    for lengths in ([0.1, 0.2], [0.3, 0.1]):
        params = params.at[b].set(length=run._ops.array(run, lengths))
        length = np.asarray(lengths) + 0.1
        inertia = 1000 * np.pi * 0.01**2 * length * (length**2 / 3 + 0.01**2 / 4)
        np.testing.assert_allclose(
            host(run.inertia_matrix(params, state))[:, 0, 0], inertia
        )
        np.testing.assert_allclose(host(run.kinetic_energy(params, state)), 2 * inertia)
