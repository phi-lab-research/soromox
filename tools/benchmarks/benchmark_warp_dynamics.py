"""Time state derivatives of unforced forward dynamics on fixed bases.

Run with JAX_PLATFORMS=cpu python -m tools.benchmarks.benchmark_warp_dynamics.
Warp performs the entire timed computation. JAX supplies the reference and
constant passive force coefficients for these linear material models.
"""

import argparse
import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp

from soromox.execution.warp import WarpEvaluator
from tools.benchmarks._benchmark_common import (
    _gvs_basis_order_factory,
    _pcs_factory,
    _planar_pcs_factory,
)

Matrix = wp.array2d[wp.float64]
Tensor = wp.array3d[wp.float64]


@wp.func
def solve(L: Matrix, x: Matrix, r: int):
    n = L.shape[0]
    for i in range(n):
        value = x[r, i]
        for j in range(i):
            value -= L[i, j] * x[r, j]
        x[r, i] = value / L[i, i]
    for k in range(n):
        i = n - 1 - k
        value = x[r, i]
        for j in range(i + 1, n):
            value -= L[j, i] * x[r, j]
        x[r, i] = value / L[i, i]


@wp.kernel(enable_backward=False)
def acceleration(
    M: Tensor,
    b: Matrix,
    g: Matrix,
    q: Matrix,
    v: Matrix,
    K: Matrix,
    D: Matrix,
    offset: Matrix,
    L: Matrix,
    a: Matrix,
):
    n = L.shape[0]
    for i in range(n):
        for j in range(i + 1):
            entry = M[0, i, j]
            for k in range(j):
                entry -= L[i, k] * L[j, k]
            if i == j:
                L[i, j] = wp.sqrt(entry)
            else:
                L[i, j] = entry / L[j, j]
        rhs = -b[0, i] - g[0, i] - offset[0, i]
        for j in range(n):
            rhs -= K[i, j] * q[0, j] + D[i, j] * v[0, j]
        a[0, i] = rhs
    solve(L, a, 0)


@wp.kernel(enable_backward=False)
def push_solve(
    L: Matrix,
    a: Matrix,
    K: Matrix,
    D: Matrix,
    dq: Matrix,
    dv: Matrix,
    dM: Tensor,
    db: Matrix,
    dg: Matrix,
    da: Matrix,
    result: Matrix,
):
    # M da = -dM a - db - dg - K dq - D dv.
    r = wp.tid()
    for i in range(L.shape[0]):
        rhs = -db[r, i] - dg[r, i]
        for j in range(L.shape[0]):
            rhs -= dM[r, i, j] * a[0, j] + K[i, j] * dq[r, j] + D[i, j] * dv[r, j]
        da[r, i] = rhs
    solve(L, da, r)
    for i in range(result.shape[0]):
        result[i, r] = da[r, i]


@wp.kernel(enable_backward=False)
def pull_solve(L: Matrix, a: Matrix, force: Matrix, mass: Tensor):
    # For output r, seed both forces with -M^{-T} e_r.
    r = wp.tid()
    for i in range(L.shape[0]):
        force[r, i] = wp.float64(-1.0) if i == r else wp.float64(0.0)
    solve(L, force, r)
    for i in range(L.shape[0]):
        for j in range(L.shape[0]):
            mass[r, i, j] = force[r, i] * a[0, j]


@wp.kernel(enable_backward=False)
def assemble(
    K: Matrix,
    D: Matrix,
    force: Matrix,
    qbar: Matrix,
    vbar: Matrix,
    seed: Matrix,
    result: Matrix,
):
    r, c = wp.tid()
    n = K.shape[0]
    value = wp.float64(0.0)
    for i in range(n):
        if result.shape[1] == 1 or i == c % n:
            x = qbar[r, i]
            y = vbar[r, i]
            for j in range(n):
                x += K[j, i] * force[r, j]
                y += D[j, i] * force[r, j]
            if result.shape[1] == 1:
                value += x * seed[0, i] + y * seed[0, i + n]
            elif c < n:
                value = x
            else:
                value = y
    result[r, c] = value


@wp.kernel(enable_backward=False)
def configuration_rate(dv: Matrix, result: Matrix):
    i, r = wp.tid()
    result[i, r] = dv[r, i]


def prepare(model, device, state, coefficients, seeds, outputs):
    n = model.num_velocities
    count = len(seeds)
    op = WarpEvaluator(model, device=device).prepare_dynamics_terms()

    def array(x):
        return wp.array(np.ascontiguousarray(x), dtype=wp.float64, device=device)

    def empty(*shape):
        return wp.empty(shape, dtype=wp.float64, device=device)

    def launch(kernel, dim, *args):
        wp.launch(kernel, dim, list(args), device=device)

    q, v = map(array, np.split(state[None, :], 2, axis=1))
    K, D, offset = map(array, coefficients)
    dq, dv = map(array, np.split(seeds, 2, axis=1))
    seed = array(seeds)
    L, a = empty(n, n), empty(1, n)
    da = empty(count, n)
    forward, reverse = empty(outputs, count), empty(outputs, count)
    # For the full state derivative, qdot = v has a known Jacobian.
    full = outputs == 2 * n
    forward_a = forward[n:] if full else forward
    reverse_a = reverse[n:] if full else reverse
    outputs = min(n, outputs)
    mass, force = empty(outputs, n, n), empty(outputs, n)
    terms = op.allocate_outputs()
    push = op.prepare_jvp(directions=count)
    pull = op.prepare_vjp(directions=outputs)

    def primal(t):
        launch(acceleration, 1, t.inertia, t.bias, t.gravity, q, v, K, D, offset, L, a)

    def fwd():
        t, dt = push(q, v, dq, dv)
        primal(t)
        launch(
            push_solve,
            count,
            L,
            a,
            K,
            D,
            dq,
            dv,
            dt.inertia,
            dt.bias,
            dt.gravity,
            da,
            forward_a,
        )
        if full:
            launch(configuration_rate, (n, count), dv, forward)
        return forward

    def rev():
        op.launch(q, v, outputs=terms)
        primal(terms)
        launch(pull_solve, outputs, L, a, force, mass)
        x, y = pull(q, v, inertia=mass, bias=force, gravity=force)
        launch(assemble, reverse_a.shape, K, D, force, x, y, seed, reverse_a)
        if full:
            launch(configuration_rate, (n, count), dv, reverse)
        return reverse

    return fwd, rev


def measure(model, devices, repeats):
    n = model.num_velocities
    state = np.linspace(-0.02, 0.03, 2 * n)
    q, v = jnp.split(jnp.asarray(state), 2)
    K, D = model.passive_force_jacobians(q, v)
    offset = model.passive_force(q, v) - K @ q - D @ v

    def dynamics(y):
        return model.forward_dynamics(0.0, y)

    jac = np.asarray(jax.jacfwd(dynamics)(jnp.asarray(state)))
    for device in devices:
        for outputs in (1, n, 2 * n):
            for query, seeds in [
                ("jvp", np.linspace(-1.0, 0.7, 2 * n)[None, :]),
                ("jacobian", np.eye(2 * n)),
            ]:
                calls = prepare(
                    model, device, state, (K, D, offset[None, :]), seeds, outputs
                )
                expected = (jac if outputs == 2 * n else jac[n : n + outputs]) @ seeds.T
                samples = [[], []]
                errors = []
                for call in calls:
                    for _ in range(3):
                        actual = call().numpy()
                        np.testing.assert_allclose(
                            actual, expected, rtol=1e-6, atol=1e-6
                        )
                    errors.append(
                        np.max(abs(actual - expected)) / np.max(abs(expected))
                    )
                for i in range(repeats):
                    for index in (i % 2, 1 - i % 2):
                        start = time.perf_counter_ns()
                        for _ in range(10):
                            calls[index]()
                        wp.synchronize_device(device)
                        samples[index].append((time.perf_counter_ns() - start) / 10000)
                for mode, times, error in zip(
                    ("forward", "reverse"), samples, errors, strict=True
                ):
                    yield {
                        "device": device,
                        "inputs": 2 * n,
                        "outputs": outputs,
                        "query": query,
                        "mode": mode,
                        "repeats": repeats,
                        "calls_per_sample": 10,
                        "median_us": np.median(times),
                        "p25_us": np.percentile(times, 25),
                        "p75_us": np.percentile(times, 75),
                        "relative_max_error": error,
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda:0"])
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--output", type=Path, default=Path("warp_dynamics.csv"))
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    wp.init()
    with args.output.open("w", newline="") as stream:
        writer = None
        for name, factory, sizes in [
            ("PlanarPCS", _planar_pcs_factory, (1, 3)),
            ("PCS", _pcs_factory, (1, 3)),
            ("GVS", _gvs_basis_order_factory, (1, 2)),
        ]:
            for size in sizes:
                print(name, size, flush=True)
                model = factory(size, backend="jax")
                for data in measure(model, args.devices, args.repeats):
                    row = dict(
                        system=name,
                        segments=1 if name == "GVS" else size,
                        order=size if name == "GVS" else 0,
                        **data,
                    )
                    if writer is None:
                        writer = csv.DictWriter(
                            stream, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()


if __name__ == "__main__":
    main()
