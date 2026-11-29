"""Diagnose the 576-DOF production comparison in separate source-tree workers.

This reports coefficient agreement, solve residuals and JVP/VJP duality. It is
not a higher-precision reference solution and does not waive failed tolerances.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def worker(args):
    sys.path.insert(0, str(args.source_root / "src"))
    os.sched_setaffinity(0, {args.cpu})
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmark_gvs_recursive import CASES, make_model, state

    jax.config.update("jax_enable_x64", True)
    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU required")
    CASES["long32"] = (32, 2, 7, False, False)
    model = make_model("long32")
    q, v = state(model)
    tq = jnp.cos(jnp.arange(q.size) + 0.2) / jnp.sqrt(q.size)
    tv = jnp.sin(jnp.arange(v.size) + 0.4) / jnp.sqrt(v.size)

    def coefficients(q, v):
        m, c, g = model.dynamics_terms(q, v, backend="jax")
        rhs = (
            model.actuation_force(
                q, jnp.zeros(model.num_actuators), qd=v, backend="jax"
            )
            - c
            - g
            - model.elastic_force(q)
            - model.damping_matrix(q) @ v
        )
        return 0.5 * (m + m.T), rhs

    def fd(q, v):
        return model.forward_dynamics(0.0, model.pack_state(q, v), backend="jax")

    coeff_jvp = jax.jit(lambda q, v: jax.jvp(coefficients, (q, v), (tq, tv)))
    fd_jvp = jax.jit(lambda q, v: jax.jvp(fd, (q, v), (tq, tv)))
    cotangent = jnp.sin(jnp.arange(model.state_size) + 0.7) / jnp.sqrt(model.state_size)

    @jax.jit
    def fd_vjp(q, v):
        value, pullback = jax.vjp(fd, q, v)
        return value, pullback(cotangent)

    arrays = {}
    for index, scale in enumerate((1.0, 0.7)):
        (m, rhs), (dm, drhs) = coeff_jvp(q * scale, v * scale)
        value, tangent = fd_jvp(q * scale, v * scale)
        _, (gq, gv) = fd_vjp(q * scale, v * scale)
        for name, array in {
            "m": m,
            "rhs": rhs,
            "dm": dm,
            "drhs": drhs,
            "value": value,
            "tangent": tangent,
            "gq": gq,
            "gv": gv,
            "tq": tq,
            "tv": tv,
            "cotangent": cotangent,
        }.items():
            arrays[f"{index}_{name}"] = np.asarray(array)
    np.savez(args.output, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--source-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.source_root:
        worker(args)
        return
    if args.baseline_root is None:
        parser.error("--baseline-root is required")
    import numpy as np

    root = Path(__file__).resolve().parents[2]
    records = []
    with tempfile.TemporaryDirectory(prefix="gvs-conditioning-") as tmp:
        arrays = {}
        for label, source in (("previous", args.baseline_root), ("recursive", root)):
            output = Path(tmp) / f"{label}.npz"
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--source-root",
                    str(source.resolve()),
                    "--cpu",
                    str(args.cpu),
                    "--output",
                    str(output),
                ],
                check=True,
            )
            with np.load(output) as data:
                arrays[label] = dict(data)
        for index, scale in enumerate((1.0, 0.7)):

            def get(label, name, index=index):
                return arrays[label][f"{index}_{name}"]

            m, rhs, dm, drhs = (
                get("previous", name) for name in ("m", "rhs", "dm", "drhs")
            )
            record = {
                "state_scale": scale,
                "mass_condition_number_2": float(np.linalg.cond(m)),
                "coefficient_relative_errors": {},
                "implementations": {},
            }
            for name in ("m", "rhs", "dm", "drhs"):
                a, b = get("previous", name), get("recursive", name)
                record["coefficient_relative_errors"][name] = float(
                    np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30)
                )
            for label in arrays:
                # Use the reference coefficients for BOTH implementations.
                a, da = get(label, "value")[576:], get(label, "tangent")[576:]
                lhs = get(label, "cotangent") @ get(label, "tangent")
                adjoint = get(label, "tq") @ get(label, "gq") + get(label, "tv") @ get(
                    label, "gv"
                )
                record["implementations"][label] = {
                    "scaled_primal_residual": float(
                        np.linalg.norm(m @ a - rhs)
                        / (np.linalg.norm(m) * np.linalg.norm(a) + np.linalg.norm(rhs))
                    ),
                    "scaled_tangent_residual": float(
                        np.linalg.norm(m @ da + dm @ a - drhs)
                        / (
                            np.linalg.norm(m) * np.linalg.norm(da)
                            + np.linalg.norm(dm) * np.linalg.norm(a)
                            + np.linalg.norm(drhs)
                        )
                    ),
                    "relative_jvp_vjp_duality_error": float(
                        abs(lhs - adjoint) / max(abs(lhs), abs(adjoint), 1e-30)
                    ),
                }
            records.append(record)
    sources = (
        "src/soromox/systems/gvs/core.py",
        "src/soromox/systems/gvs/recursive.py",
    )
    args.output.write_text(
        json.dumps(
            {
                "dofs": 576,
                "float64": True,
                "cpu_core": args.cpu,
                "source_sha256": {
                    label: {
                        name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                        for name in sources
                    }
                    for label, source in (
                        ("previous", args.baseline_root),
                        ("recursive", root),
                    )
                },
                "results": records,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
