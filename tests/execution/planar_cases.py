"""Local xy motion on stationary and rolling bases."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from soromox import model as sm
from soromox.execution import NumericalError


def check_planar(backend: str, device: str, host: Callable[[Any], np.ndarray]) -> None:
    """Compare local planar motion with spatial transport on fixed and rolling bases.

    Args:
        backend: Numerical backend to prepare.
        device: Target device.
        host: Convert native results to NumPy for comparison.

    Returns:
        None. Check accelerations, base reactions, derivatives and invalid reference strain.
    """
    for rolling in (True, False):
        results = []
        for plane in ("xy", None):
            link = sm.LinkSpec(
                "bend",
                length=0.15,
                density=1000.0,
                material=sm.IsotropicMaterial(2.0e6, 0.45),
                cross_section=sm.CrossSection.circular(radius=0.01),
                strain_plane=plane,
            )
            joint = (
                sm.JointSpec.revolute("roll", axis=(1, 0, 0))
                if rolling
                else sm.JointSpec.fixed()
            )
            spec = sm.ModelSpec(link, root_joint=joint)
            model = spec.build(
                spatial_discretization=sm.GVS.legendre(
                    order=int(rolling),
                    strain_components=("kappa_z",),
                    quadrature=sm.GaussLegendre(points=12 if rolling else 5),
                )
            )
            run = model.prepare(
                backend=backend,
                device=device,
                dtype="float64",
                forward_dynamics_solver="recursive" if plane else "dense",
            )
            params = run.parameters()
            q = run._ops.array(run, [[0.45, 1.2, 0.6]] if rolling else [[0.0]])
            v = run._ops.array(run, [[2.0, 0.0, 0.0]] if rolling else [[1.0]])
            state = run.state(params, q=q, v=v)
            terms = run.dynamics_terms(params, state)
            results.append(
                [
                    host(t)
                    for t in (
                        terms.inertia_matrix,
                        terms.gravity_force,
                        terms.coriolis_force,
                        run.forward_dynamics(params, state),
                    )
                ]
            )
            if plane:
                assert (
                    "planar"
                    in run.query("dynamics_terms").explain()["links"][0]["bend"]
                )
                invalid = params.at[link].set(
                    reference_strain=run._ops.array(run, [[0.1, 0, 0, 1, 0, 0]])
                )
                with pytest.raises(NumericalError):
                    run.forward_kinematics(invalid, state, link.tip)
                with pytest.raises(NumericalError):
                    run.passive_force(invalid, state)
                with pytest.raises(NumericalError):
                    run.forward_dynamics(invalid, state)
                if rolling:
                    np.testing.assert_allclose(
                        results[0][0][0, 0, 0], 3.38593e-6, rtol=2.0e-6
                    )
                    np.testing.assert_allclose(
                        -results[0][1][0, 0], -1.40308e-3, rtol=5.0e-6
                    )
                    np.testing.assert_allclose(
                        results[0][2][0, 1:], [-4.39039e-6, 1.93764e-6], rtol=5.0e-6
                    )
                else:
                    jac = host(run.jacobian(params, state, link.tip))
                    _, variation = run.query(
                        "forward_kinematics", wrt=("state",), modes=("jvp",)
                    ).jvp(
                        params, state, link.tip, tangents={"state": state.tangent(q=v)}
                    )
                    np.testing.assert_allclose(
                        host(variation)[0, :3, 3], jac[0, 3:, 0], atol=1.0e-12
                    )
                    np.testing.assert_allclose(
                        jac[0, :, 0], [0, 0, 0.15, 0, 0.15**2 / 2, 0], atol=1.0e-12
                    )
        for projected, spatial in zip(*results, strict=True):
            np.testing.assert_allclose(projected, spatial, atol=1.0e-12)
