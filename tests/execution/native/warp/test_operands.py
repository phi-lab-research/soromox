"""Mixed model inputs, data ownership and status on native Warp devices."""

import gc
from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from soromox import ModelRuntime
from soromox import model as sm
from soromox.execution import NumericalError, StatusCode
from soromox.execution.warp.operands import can_read_on_host
from tests.cases.inputs import FIVE_WORLDS
from tests.cases.mechanisms import filtered_flexor, hinged_rod


def test_five_worlds(device: str) -> None:
    """Check table values before integration and preserve row order during resets.

    Args:
        device: Warp device alias.
    """
    bend = sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    spec = filtered_flexor()
    a = spec.root
    b = hinged_rod().links[1]
    flexor = replace(spec.actuators[0], command_filter=None)
    extensor = sm.ActuatorSpec(
        "extensor",
        transmission=sm.Tendon(sm.Span(b.base, b.tip)),
        model=sm.DirectEffort(),
    )
    short = spec.with_actuators(flexor).build(spatial_discretization=bend)
    long = (
        spec.attach(b, parent=a.tip)
        .with_actuators(flexor, extensor)
        .build(spatial_discretization=bend)
    )
    run = ModelRuntime.from_models(
        [short, long, short, long, short], backend="warp", device=device
    )

    def rows(x: list) -> wp.array:
        """Copy the requested rows to the test device.

        Args:
            x: Nested values with a leading world axis.

        Returns:
            Contiguous array of single precision values.
        """
        return wp.array(x, dtype=wp.float32, device=device)

    p = (
        run.parameters()
        .at[short]
        .set(link_length=rows([[0.2]]), link_density=rows([[950], [1000], [1050]]))
    )
    p = p.at[long].set(
        link_length=rows([[0.12, 0.08], [0.14, 0.09]]),
        link_density=rows([[1000, 1100]]),
    )
    x = run.state(p).at[short].set(q=rows([[0.1]]), v=rows([[0], [0.2], [0.4]]))
    x = x.at[long].set(q=rows([[0.1, -0.1], [0.3, -0.2]]), v=rows([[0, 0]]))
    u = run.control().at[short].set(flexor=rows([[2]]))
    u = u.at[long].set(flexor=rows([[3], [4]]), extensor=rows([[1]]))
    assert p[short].world_ids == (0, 2, 4)
    assert p[long][b].density.shape == (1,)
    assert u[long][extensor].u.shape == (1, 1)
    assert x[long[a:b]].q.shape == (2, 2)
    assert x[long].actuator_state.shape == (2, 0)
    for i, expected in enumerate(FIVE_WORLDS):
        for data, name, reference in (
            (p, "link_length", expected.length),
            (p, "link_density", expected.density),
            (x, "q", expected.q),
            (x, "v", expected.v),
            (u, "u", expected.tension),
        ):
            np.testing.assert_allclose(
                getattr(data.world(i), name).numpy(), [reference]
            )
    with pytest.raises(ValueError, match="Ambiguous"):
        p[a]
    with pytest.raises(ValueError, match="promote"):
        p.world(2)[a].assign(length=rows([0.3]))
    x2 = x.at.worlds([3, 1])[b, a].set(q=rows([[1, 2], [3, 4]]))
    np.testing.assert_equal(x2[long].q.numpy(), [[4, 3], [2, 1]])
    np.testing.assert_allclose(x[long].q.numpy(), [[0.1, -0.1], [0.3, -0.2]])
    ptr = x[short].q.ptr
    x.world(2).assign(q=rows([[9]]))
    assert ptr == x[short].q.ptr
    np.testing.assert_allclose(x[short].q.numpy(), [[0.1], [9], [0.1]])
    buf = u[long][flexor].u
    u[long].assign(flexor=rows([[7.0]]))
    assert buf.ptr == u[long][flexor].u.ptr
    np.testing.assert_equal(buf.numpy(), [[7], [7]])


def test_status_and_import(device: str) -> None:
    """Retain producer storage and commit only successful rows.

    Args:
        device: Warp device alias.
    """
    m = filtered_flexor().build(spatial_discretization=sm.GVS.rigid())
    run = m.prepare(backend="warp", device=device, num_worlds=2)
    source = wp.ones((2, 1), dtype=wp.float32, device=device)
    view = run.import_arrays(source, copy=False)
    dest = run.import_arrays(source)
    assert source.ptr == view.ptr != dest.ptr
    del source
    gc.collect()
    dest.zero_()
    status = run.status()
    for code in (StatusCode.SINGULAR, StatusCode.NO_CONVERGENCE):
        status.record(
            wp.array([0, int(code)], dtype=wp.int32, device=device), operation=2
        )
    status.commit(view, dest)
    np.testing.assert_array_equal(dest.numpy(), [[1], [0]])
    with pytest.raises(NumericalError, match="world 1: SINGULAR"):
        status.raise_if_failed()
    status.clear()
    status.raise_if_failed()
    if device != "cpu":
        with pytest.raises(ValueError, match="cuda"):
            run.control(flexor=wp.ones((2, 1), dtype=wp.float32, device="cpu"))


def test_host_access_during_capture(device: str) -> None:
    """Inspect ordinary arrays only outside graph capture.

    Args:
        device: Warp device name.
    """
    values = wp.ones(2, device=device)
    assert can_read_on_host(values)
    if device != "cpu":
        with wp.ScopedCapture(device=device):
            assert not can_read_on_host(values)
            values.zero_()
        assert can_read_on_host(values)
