"""Diagnose FP64 forward-dynamics derivative discrepancies on a 32-link GVS.

Run on CPU with PYTHONPATH=src. Optional snapshots are the NPZ files emitted
by benchmark_gvs_recursive_ad.py workers; otherwise the products are recomputed.
This is a numerical diagnostic, not a timing benchmark or a higher-precision
reference solution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})

    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmark_gvs_recursive import CASES, make_model, state

    from soromox.systems import GVS
    from soromox.systems.gvs import recursive

    if not hasattr(GVS, "_assemble_dynamics_terms_impl"):
        raise RuntimeError(
            "This historical diagnostic requires the pre-migration source tree. "
            "Use check_gvs_production_conditioning.py --baseline-root instead."
        )

    jax.config.update("jax_enable_x64", True)
    if jax.default_backend() != "cpu":
        raise RuntimeError("Use JAX_PLATFORMS=cpu")
    CASES["long32"] = (32, 2, 7, False, False)
    model = make_model("long32")
    q, v = state(model)
    n = model.num_velocities
    tq = jnp.cos(jnp.arange(q.size) + 0.2) / jnp.sqrt(q.size)
    tv = jnp.sin(jnp.arange(v.size) + 0.4) / jnp.sqrt(v.size)

    def coefficients(q, v, implementation):
        if implementation == "current":
            m, c, g = model.dynamics_terms(q, v, backend="jax")
        else:
            m, c, g = recursive.dynamics_terms(model, q, v)
        rhs = (
            model.actuation_force(
                q, jnp.zeros(model.num_actuators), qd=v, backend="jax"
            )
            - c
            - g
            - model.elastic_force(q)
            - model.damping_matrix(q) @ v
        )
        # Match the shared CPU Cholesky solve, including symmetrization.
        return 0.5 * (m + m.T), rhs

    coefficients_jvp = jax.jit(
        lambda q, v, implementation: jax.jvp(
            lambda q, v: coefficients(q, v, implementation), (q, v), (tq, tv)
        ),
        static_argnames=("implementation",),
    )

    def fd(q, v, implementation):
        if implementation == "current":
            return model.forward_dynamics(0.0, model.pack_state(q, v), backend="jax")
        return recursive.forward_dynamics(model, 0.0, model.pack_state(q, v))

    fd_jvp = jax.jit(
        lambda q, v, implementation: jax.jvp(
            lambda q, v: fd(q, v, implementation), (q, v), (tq, tv)
        ),
        static_argnames=("implementation",),
    )

    def relative(a, b):
        return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30))

    results = []
    for index, scale in enumerate((1.0, 0.7)):
        qi, vi = q * scale, v * scale
        reference = jax.tree.map(np.asarray, coefficients_jvp(qi, vi, "current"))
        proposed = jax.tree.map(np.asarray, coefficients_jvp(qi, vi, "recursive"))
        (m, rhs), (dm, drhs) = reference
        record = {
            "state_scale": scale,
            "mass_condition_number_2": float(np.linalg.cond(m)),
            "coefficient_relative_errors": {
                name: relative(a, b)
                for name, a, b in zip(
                    ("M", "rhs", "dM", "drhs"),
                    jax.tree.leaves(reference),
                    jax.tree.leaves(proposed),
                    strict=True,
                )
            },
            "implementations": {},
        }
        for implementation in ("current", "recursive"):
            if args.snapshots:
                path = args.snapshots / f"long32-forward-jvp-{implementation}.npz"
                with np.load(path) as data:
                    value, tangent = (
                        data[f"arr_{index * 2}"],
                        data[f"arr_{index * 2 + 1}"],
                    )
            else:
                value, tangent = jax.tree.map(
                    np.asarray, fd_jvp(qi, vi, implementation)
                )
            a = value[model.num_coordinates : model.num_coordinates + n]
            da = tangent[model.num_coordinates : model.num_coordinates + n]
            item = {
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
            }
            if args.snapshots:
                path = args.snapshots / f"long32-forward-vjp-{implementation}.npz"
                if path.exists():
                    with np.load(path) as data:
                        gq, gv = (
                            data[f"arr_{index * 3 + 1}"],
                            data[f"arr_{index * 3 + 2}"],
                        )
                    cotangent = np.asarray(
                        jnp.sin(jnp.arange(value.size) + 0.7) / jnp.sqrt(value.size)
                    )
                    lhs, rhs_product = (
                        cotangent @ tangent,
                        np.asarray(tq) @ gq + np.asarray(tv) @ gv,
                    )
                    item["relative_jvp_vjp_duality_error"] = float(
                        abs(lhs - rhs_product) / max(abs(lhs), abs(rhs_product), 1e-30)
                    )
            record["implementations"][implementation] = item
        results.append(record)
    root = Path(__file__).resolve().parents[2]
    sources = (
        "src/soromox/systems/gvs/core.py",
        "src/soromox/systems/gvs/recursive.py",
        "tools/benchmarks/benchmark_gvs_recursive.py",
        "tools/benchmarks/check_gvs_recursive_ad_residuals.py",
    )
    args.output.write_text(
        json.dumps(
            {
                "case": "long32",
                "dofs": n,
                "jax": jax.__version__,
                "float64": True,
                "cpu_core": args.cpu,
                "used_measured_snapshots": args.snapshots is not None,
                "source_sha256": {
                    p: hashlib.sha256((root / p).read_bytes()).hexdigest()
                    for p in sources
                },
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
