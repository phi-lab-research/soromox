"""Free root motion against the rigid unit rotor."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import soromox as smx
from soromox import model as sm
from soromox.execution.runtime import ModelRuntime
from tests.execution.integration_cases import midpoint, rotor


def check_base(backend: str, device: str, host: Callable[[Any], np.ndarray]) -> None:
    """Check frame motion and configuration rates for planar and free roots.

    Args:
        backend: Numerical backend to prepare.
        device: Execution device.
        host: Copy a native result to NumPy.

    Returns:
        None. Verify retraction, frame velocities and differentiated steps.
    """
    for joint in (sm.JointSpec.free(), sm.JointSpec.planar()):
        model = sm.ModelSpec(rotor().spec.root, root_joint=joint).build()
        run = model.prepare(backend=backend, device=device, dtype="float64")
        params = run.parameters()
        free = joint.kind == "free"

        def native(x: list[list[float]] | np.ndarray, run: ModelRuntime = run) -> Any:
            """Place a direction on the current device.

            Args:
                x: Host values in world order.
                run: Runtime for the current root.

            Returns:
                Native array in double precision.
            """
            return run._ops.array(run, np.asarray(x, dtype=np.float64))

        v = native([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]] if free else [[1.0, 1.0, 0.0]])
        x = run.state(params, v=v)
        tip = model.spec.root.tip
        q = run.retract_configuration(x.q, v)
        np.testing.assert_allclose(
            host(run.configuration_difference(x.q, q)), host(v), atol=1e-10
        )
        y = run.state(params, q=q, v=v)
        world = host(run.jacobian(params, y, tip))[0]
        local = host(run.jacobian(params, y, tip, expressed_in="local"))[0]
        r = host(run.forward_kinematics(params, y, tip))[0, :3, :3]
        np.testing.assert_allclose(
            np.vstack([r @ local[:3], r @ local[3:]]), world, atol=1e-10
        )
        rate = host(run.jacobian_time_derivative(params, x, tip))[0]
        np.testing.assert_allclose(rate @ host(v)[0], [0, 0, 0, -1, 0, 0], atol=1e-10)
        dx = run.state_derivative(params, x)
        np.testing.assert_allclose(
            host(dx.q_dot), host(run.configuration_derivative(x.q, v))
        )
        assert dx.v_dot.shape == v.shape
        if free:
            negative = host(q).copy()
            negative[:, :4] *= -1
            np.testing.assert_allclose(
                host(run.configuration_difference(q, native(negative))), 0, atol=1e-10
            )
            with pytest.raises(ValueError, match="pi cut"):
                run.configuration_difference(x.q, native([[0, 0, 1, 0, 0, 0, 0]]))
            with pytest.raises(ValueError, match="zero quaternion"):
                run.configuration_difference(x.q, native([[0] * 7]))
            np.testing.assert_allclose(host(dx.v_dot), [[0, 0, 0, 0, 0, -9.81]])
            for method in (smx.SemiImplicitEuler(), midpoint()):
                step = run.integrator(method, dt=0.01)
                query = step.query("step", wrt=("state",), coordinates="tangent")
                out, record = query.linearize(params, y)
                np.testing.assert_allclose(
                    np.linalg.norm(host(out.q)[0, :4]), 1.0, atol=1e-12
                )
                with record:
                    d = y.tangent(q=v, coordinates="tangent")
                    pushed = record.jvp(state=d)
                    g = record.vjp(out.tangent(q=v, coordinates="tangent")).state
                    assert g.q.shape == pushed.q.shape == v.shape
                    for product in (pushed, g):
                        assert product[joint].q_offsets == (0, 6)
                        np.testing.assert_array_equal(
                            host(product[joint].q), host(product.q)
                        )
                    np.testing.assert_allclose(host(pushed.q), host(v), atol=1e-10)
                    np.testing.assert_allclose(host(g.q), host(v), atol=1e-10)


def check_configuration_rows(
    backend: str, device: str, host: Callable[[Any], np.ndarray]
) -> None:
    """Check the two coordinate widths and independent world broadcasting.

    Args:
        backend: Numerical backend used to prepare the rotor.
        device: Backend device name.
        host: Copy native arrays to NumPy for comparison.

    Returns:
        None. Check the shape and value of each configuration operation.
    """
    model = sm.ModelSpec(rotor().spec.root, root_joint=sm.JointSpec.free()).build()
    run = model.prepare(backend=backend, device=device, dtype="float64", num_worlds=2)
    q = run.import_arrays(np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]))
    values = np.array([[0.0, 0.0, 0.2, 0.3, 0.0, 0.0], [0.0, 0.0, -0.5, 0.0, 0.1, 0.0]])
    increments = run.import_arrays(values)
    updated = run.retract_configuration(q, displacement=increments)
    assert updated.shape == (2, 7)
    recovered = run.configuration_difference(q_from=q, q_to=updated)
    np.testing.assert_allclose(host(recovered), values, atol=1e-12)
    translation = run.import_arrays(np.array([[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]]))
    q_dot = run.configuration_derivative(updated, translation)
    np.testing.assert_allclose(host(q_dot), [[0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0]] * 2)
    with pytest.raises(ValueError, match="displacement.*6 columns"):
        run.retract_configuration(q, displacement=q)
    with pytest.raises(ValueError, match="q_to.*7 columns"):
        run.configuration_difference(q, increments)
    with pytest.raises(
        ValueError, match="Unknown configuration operation unregistered"
    ):
        run._ops.apply_configuration_operation(q, q, "unregistered", has_free_root=True)
