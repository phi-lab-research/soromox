"""Benchmark PCS dynamics derivatives on CPU in float64.

Run directly (not part of normal pytest collection)::

    python tests/systems/benchmark_pcs_derivative_methods.py
    python tests/systems/benchmark_pcs_derivative_methods.py --output-dir results/pcs

Defaults: 1/2/4/8/16/32 segments, JVP, VJP, jacfwd, jacrev and an
8-step Euler rollout gradient; three warmups and ten blocks of five
synchronized calls. Each case runs in a fresh process. Compilation is
reported separately. Explicit JVP/VJP use the full state Jacobian; both
full-Jacobian rows measure the same explicit API. Rollout gradients include
initial state and all controls, using a discrete adjoint for the explicit API.

Writes five PNG/SVG graphs, a text timing table, and JSON/CSV raw results.
Requires the project's test dependencies, including matplotlib. The GVS
companion imports this module to share the exact protocol and reporting.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
METHODS = ("explicit_analytical", "jax_default", "jax_custom")
QUERIES = ("jvp", "vjp", "jacfwd", "jacrev", "rollout_gradient")
SHARED_SOURCE_FILES = (
    "src/soromox/systems/_dynamics.py",
    "src/soromox/systems/soft_robot.py",
    "src/soromox/utils/lie_algebra/se3.py",
    "src/soromox/utils/motion_subspace.py",
    "tests/systems/benchmark_pcs_derivative_methods.py",
    "tests/systems/benchmark_gvs_derivative_methods.py",
)
MODEL_SOURCE_FILES = {
    "pcs": (
        "src/soromox/systems/pcs/pcs.py",
        "src/soromox/systems/pcs/_derivatives.py",
    ),
    "gvs": (
        "src/soromox/systems/gvs/core.py",
        "src/soromox/systems/gvs/_derivatives.py",
        "src/soromox/systems/gvs/_dynamics.py",
        "src/soromox/systems/gvs/_assembly.py",
        "src/soromox/systems/gvs/construction.py",
        "src/soromox/systems/gvs/params.py",
    ),
}


def make_link_specs(num_segments):
    """Shared physical link specifications for the PCS and GVS benchmarks."""
    from soromox.systems import (
        LinkSpec,
        RodConstitutiveLaw,
        TorsionRodModel,
        TransverseShearRodModel,
    )

    return [
        LinkSpec.circular(
            constitutive_law=RodConstitutiveLaw(
                transverse_shear=TransverseShearRodModel.UNIFORM,
                torsion=TorsionRodModel.POLAR_MOMENT,
            ),
            length=0.1,
            radius=0.02,
            density=1050.0,
            young_modulus=6e5,
            shear_modulus=2.5e5,
            material_damping_coefficient=5e-4,
            reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        )
        for _ in range(num_segments)
    ]


def build_system(num_segments, gauss_points=5):
    """Build the full-strain fixed-base PCS model used in earlier benchmarks."""
    import jax.numpy as jnp

    from soromox.systems import PCS, PCSStructure

    return PCS.from_links(
        make_link_specs(num_segments),
        base_pose=jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        gravity=jnp.array([0.0, 0.0, -9.81]),
        structure=PCSStructure(num_gauss_points=gauss_points),
        backend="jax",
    )


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(value, reference, rtol, atol):
    import jax
    import numpy as np

    values, tree = jax.tree.flatten(value)
    references, other = jax.tree.flatten(reference)
    if tree != other:
        raise ValueError("Derivative output structures differ")
    absolute = scaled = 0.0
    outside = 0
    for value, reference in zip(values, references, strict=True):
        value, reference = np.asarray(value), np.asarray(reference)
        if (
            value.shape != reference.shape
            or not np.isfinite(value).all()
            or not np.isfinite(reference).all()
        ):
            raise ValueError("Nonfinite or differently shaped derivative outputs")
        error = np.abs(value - reference)
        local_abs = float(np.max(error))
        absolute = max(absolute, local_abs)
        scaled = max(scaled, local_abs / max(float(np.max(np.abs(reference))), atol))
        outside += int(np.count_nonzero(error > atol + rtol * np.abs(reference)))
    return {
        "passed": outside == 0,
        "max_abs": absolute,
        "max_scaled": scaled,
        "entries_outside_tolerance": outside,
    }


def build_query(model, query, method, y, u, direction, cotangent, steps, dt):
    """Return identical derivative quantities using explicit or JAX rules."""
    import jax
    import jax.numpy as jnp

    def dynamics(state, control):
        return model.forward_dynamics(0.0, state, (control,))

    def explicit_matrix(state, control):
        return model.forward_dynamics_state_jacobian(0.0, state, (control,))

    explicit = method == "explicit_analytical"
    if query == "jvp":
        if explicit:
            return (
                lambda state, control, seed: explicit_matrix(state, control) @ seed,
                (y, u, direction),
            )
        return lambda state, control, seed: jax.jvp(
            lambda point: dynamics(point, control), (state,), (seed,)
        )[1], (y, u, direction)
    if query == "vjp":
        if explicit:
            return (
                lambda state, control, seed: explicit_matrix(state, control).T @ seed,
                (y, u, cotangent),
            )
        return lambda state, control, seed: jax.vjp(
            lambda point: dynamics(point, control), state
        )[1](seed)[0], (y, u, cotangent)
    if query in ("jacfwd", "jacrev"):
        if explicit:
            return explicit_matrix, (y, u)
        transform = jax.jacfwd if query == "jacfwd" else jax.jacrev
        return transform(dynamics, argnums=0), (y, u)

    def advance(state, control):
        return state + dt * dynamics(state, control)

    def loss(initial, controls):
        def step(state, control):
            return advance(state, control), None

        final, _ = jax.lax.scan(step, initial, controls)
        return jnp.mean(final**2)

    def explicit_rollout_gradient(initial, controls):
        def forward(state, control):
            return advance(state, control), state

        final, states = jax.lax.scan(forward, initial, controls)
        terminal = 2.0 * final / final.size

        def backward(adjoint, inputs):
            state, control = inputs
            state_jacobian, input_jacobian, _ = model.forward_dynamics_jacobians(
                0.0, state, (control,)
            )
            control_gradient = dt * (input_jacobian.T @ adjoint)
            previous = adjoint + dt * (state_jacobian.T @ adjoint)
            return previous, control_gradient

        return jax.lax.scan(backward, terminal, (states, controls), reverse=True)

    controls = jnp.broadcast_to(u, (steps, u.size))
    return (
        explicit_rollout_gradient if explicit else jax.grad(loss, argnums=(0, 1))
    ), (y, controls)


def worker(args):
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jax.numpy as jnp
    import numpy as np

    from soromox import custom_jvp_mode

    jax.config.update("jax_enable_x64", True)
    n, query = int(args.worker[0]), args.worker[1]
    if args.system == "gvs":
        from benchmark_gvs_derivative_methods import build_system as factory
    else:
        factory = build_system
    model = factory(n, 5)
    if not model._supports_analytical_dynamics():
        raise ValueError(
            f"{args.system} model does not support the explicit analytical dynamics path"
        )
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    q = 1e-3 * jax.random.normal(keys[0], (model.num_coordinates,))
    v = 1e-3 * jax.random.normal(keys[1], (model.num_velocities,))
    y, u = model.pack_state(q, v), jnp.zeros(model.num_actuators)
    assert model.num_coordinates == model.num_velocities == model.num_actuators == 6 * n
    np.testing.assert_array_equal(model.actuation_matrix(q), np.eye(6 * n))

    direction, cotangent = (jax.random.normal(key, y.shape) for key in keys[2:])
    direction /= jnp.linalg.norm(direction)
    cotangent /= jnp.linalg.norm(cotangent)

    # Instrument tracing only. No counters or callbacks execute in compiled code.
    if args.system == "pcs":
        owner = importlib.import_module("soromox.systems.pcs.pcs")
        hooks = (
            "motion_subspace_with_derivatives",
            "motion_subspace_wrench_jacobian",
        )
    else:
        owner = type(model)
        hooks = (
            "_inertial_force_jacobians",
            "_inverse_dynamics_jacobian_forward_pass",
            "_inertial_force_state_pushforward",
        )
    active = {"name": None}
    calls = {name: dict.fromkeys(hooks, 0) for name in METHODS}
    for hook in hooks:

        def observed(*values, _fn=getattr(owner, hook), _hook=hook, **kwargs):
            calls[active["name"]][_hook] += 1
            return _fn(*values, **kwargs)

        setattr(owner, hook, observed)

    outputs, executables, stats = {}, {}, {}
    methods = list(METHODS)
    compile_order = methods[args.order_offset :] + methods[: args.order_offset]
    for name in compile_order:
        active["name"] = name
        jax.clear_caches()
        with custom_jvp_mode(name == "jax_custom"):
            function, inputs = build_query(
                model,
                query,
                name,
                y,
                u,
                direction,
                cotangent,
                args.rollout_steps,
                args.rollout_dt,
            )
            jax.block_until_ready(inputs)
            start = time.perf_counter()
            executable = jax.jit(function).lower(*inputs).compile()
            compile_s = time.perf_counter() - start
            output = jax.block_until_ready(executable(*inputs))
            for _ in range(args.warmups):
                jax.block_until_ready(executable(*inputs))
        outputs[name] = jax.tree.map(np.asarray, output)
        if query in ("jacfwd", "jacrev"):
            assert output.shape == (12 * n, 12 * n)
        elif query in ("jvp", "vjp"):
            assert output.shape == y.shape
        else:
            assert output[0].shape == y.shape and output[1].shape == (
                args.rollout_steps,
                u.size,
            )
        memory = executable.memory_analysis()
        stats[name] = {
            "compile_s": compile_s,
            "samples_s": [],
            "compiler_temp_bytes": memory.temp_size_in_bytes,
        }
        executables[name] = executable, inputs

    errors = {
        "explicit_vs_default": compare(
            outputs["explicit_analytical"],
            outputs["jax_default"],
            args.rtol,
            args.atol,
        ),
        "custom_vs_default": compare(
            outputs["jax_custom"], outputs["jax_default"], args.rtol, args.atol
        ),
        "explicit_vs_custom": compare(
            outputs["explicit_analytical"],
            outputs["jax_custom"],
            args.rtol,
            args.atol,
        ),
    }
    explicit_hooks = hooks if args.system == "pcs" else hooks[:2]
    assert all(calls["explicit_analytical"][hook] > 0 for hook in explicit_hooks)
    assert all(calls["jax_default"][hook] == 0 for hook in hooks)
    if args.system == "pcs":
        assert all(calls["jax_custom"][hook] == 0 for hook in hooks)
    else:
        assert calls["explicit_analytical"]["_inertial_force_state_pushforward"] == 0
        assert calls["jax_custom"]["_inertial_force_state_pushforward"] > 0
        assert calls["jax_custom"]["_inertial_force_jacobians"] == 0
        assert calls["jax_custom"]["_inverse_dynamics_jacobian_forward_pass"] == 0
    orders = []
    for repeat in range(args.repeats):
        offset = repeat % 3
        order = methods[offset:] + methods[:offset]
        if repeat % 2:
            order = order[::-1]
        orders.append(order)
        for name in order:
            executable, inputs = executables[name]
            start = time.perf_counter()
            for _ in range(args.calls_per_sample):
                jax.block_until_ready(executable(*inputs))
            stats[name]["samples_s"].append(
                (time.perf_counter() - start) / args.calls_per_sample
            )
    for values in stats.values():
        values["median_s"] = float(np.median(values["samples_s"]))
    return {
        "system": args.system,
        "setup": args.setup,
        "segments": n,
        "query": query,
        "num_coordinates": 6 * n,
        "num_velocities": 6 * n,
        "output_shapes": jax.tree.map(
            lambda value: list(value.shape), outputs["explicit_analytical"]
        ),
        "identity_actuation": True,
        "methods": stats,
        "errors": errors,
        "agreement_passed": all(e["passed"] for e in errors.values()),
        "helper_trace_calls": calls,
        "compile_order": compile_order,
        "timing_orders": orders,
        "speedups_vs_default": {
            name: stats["jax_default"]["median_s"] / stats[name]["median_s"]
            for name in METHODS
        },
        "explicit_over_custom_time_ratio": stats["explicit_analytical"]["median_s"]
        / stats["jax_custom"]["median_s"],
        "environment": {
            "python": sys.version.split()[0],
            "jax": jax.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "device": str(jax.devices("cpu")[0]),
            "x64": True,
            "cpu_affinity_pinned": False,
        },
    }


def write_results(path, document):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n")
    temporary.replace(path)
    fields = [
        "system",
        "segments",
        "query",
        "num_velocities",
        "method",
        "execution_ms",
        "compile_s",
        "speedup_vs_default",
        "compiler_temp_bytes",
        "agreement_passed",
        "max_abs_vs_default",
    ]
    with path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in document["results"]:
            for name, values in row["methods"].items():
                key = (
                    "explicit_vs_default"
                    if name == "explicit_analytical"
                    else "custom_vs_default"
                )
                writer.writerow(
                    {
                        "system": row["system"],
                        "segments": row["segments"],
                        "query": row["query"],
                        "num_velocities": row["num_velocities"],
                        "method": name,
                        "execution_ms": 1000 * values["median_s"],
                        "compile_s": values["compile_s"],
                        "speedup_vs_default": row["speedups_vs_default"][name],
                        "compiler_temp_bytes": values["compiler_temp_bytes"],
                        "agreement_passed": row["agreement_passed"],
                        "max_abs_vs_default": 0
                        if name == "jax_default"
                        else row["errors"][key]["max_abs"],
                    }
                )


def make_report(path, document):
    """Print/write timing tables and one PNG/SVG graph for each workload.

    Timings are block medians in milliseconds. Bands are interquartile ranges
    of recorded block means, not confidence intervals. Accuracy failures are
    retained in both tables and graphs; missing cases are explicitly marked.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    folder = Path(path).resolve().parent
    system = document["system"].upper()
    sizes = sorted(set(document["settings"]["segment_counts"]))
    queries = list(dict.fromkeys(document["settings"]["queries"]))
    rows = {(r["query"], r["segments"]): r for r in document["results"]}
    labels = {
        "jax_default": "JAX custom off",
        "jax_custom": "JAX custom on",
        "explicit_analytical": "Explicit analytical API",
    }
    colors = {
        "jax_default": "#666666",
        "jax_custom": "#D55E00",
        "explicit_analytical": "#0072B2",
    }
    titles = {
        "jvp": "JVP",
        "vjp": "VJP",
        "jacfwd": "Full Jacobian (jacfwd)",
        "jacrev": "Full Jacobian (jacrev)",
        "rollout_gradient": "Rollout gradient",
    }
    lines = [
        f"{system} derivative benchmark | CPU float64 | execution time in ms",
        "Median block times; compilation excluded; lower is faster.",
        "Explicit JVP/VJP multiply the full state Jacobian. Both full-Jacobian",
        "queries measure the same explicit API in separate runs.",
        "Rollout: discrete explicit adjoint versus JAX grad; initial-state and control gradients.",
        f"Agreement criterion: rtol={document['settings']['rtol']:g}, atol={document['settings']['atol']:g}.",
        "",
    ]
    methods = tuple(labels)
    for query in queries:
        lines += [
            titles[query],
            "Segments | Custom off (ms) | Custom on (ms) | Explicit API (ms) | Agreement",
            "-" * 80,
        ]
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for n in sizes:
            row = rows.get((query, n))
            if row is None:
                lines.append(f"{n:8d} | {'--':>15} | {'--':>14} | {'--':>17} | ERROR")
                continue
            times = [row["methods"][m]["median_s"] * 1000 for m in methods]
            status = "PASS" if row["agreement_passed"] else "FAIL"
            lines.append(
                f"{n:8d} | {times[0]:15.3f} | {times[1]:14.3f} | {times[2]:17.3f} | {status}"
            )
        for method, marker in zip(methods, ("s", "^", "o"), strict=True):
            present = [n for n in sizes if (query, n) in rows]
            if not present:
                continue
            samples = (
                np.array(
                    [rows[query, n]["methods"][method]["samples_s"] for n in present]
                )
                * 1000
            )
            values = np.median(samples, axis=1)
            ax.plot(
                present,
                values,
                label=labels[method],
                color=colors[method],
                marker=marker,
            )
            ax.fill_between(
                present,
                np.quantile(samples, 0.25, axis=1),
                np.quantile(samples, 0.75, axis=1),
                color=colors[method],
                alpha=0.12,
            )
            failed = [
                i
                for i, n in enumerate(present)
                if not rows[query, n]["agreement_passed"]
            ]
            if failed:
                ax.scatter(
                    np.array(present)[failed],
                    values[failed],
                    color="red",
                    marker="x",
                    zorder=5,
                )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.set_xlim(min(sizes) * 0.8, max(sizes) * 1.2)
        ax.set_xlabel("Segments")
        ax.set_ylabel("Median execution time (ms)")
        ax.set_title(f"{system}: {titles[query]}")
        ax.grid(True, alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        if any((query, n) in rows for n in sizes):
            ax.legend(frameon=False, fontsize=9)
        else:
            ax.text(0.5, 0.5, "No completed cases", ha="center", transform=ax.transAxes)
        fig.text(
            0.5,
            0.015,
            "CPU FP64 | compilation excluded | bands: timing-block IQR | red x: failed agreement",
            ha="center",
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        for suffix in ("png", "svg"):
            fig.savefig(folder / f"{query}.{suffix}", dpi=180, facecolor="white")
        plt.close(fig)
        lines.append("")
    for failure in document["failures"]:
        lines.append(
            f"ERROR: N={failure['segments']} {failure['query']}: {failure['error']}"
        )
    passed = sum(e["passed"] for r in document["results"] for e in r["errors"].values())
    total = 3 * len(queries) * len(sizes)
    max_abs = max(
        (e["max_abs"] for r in document["results"] for e in r["errors"].values()),
        default=None,
    )
    lines += [
        f"Accuracy checks passed: {passed}/{total}; maximum absolute discrepancy: {max_abs}",
        f"Results: {folder}",
    ]
    text_report = "\n".join(lines) + "\n"
    (folder / "timing_tables.txt").write_text(text_report, encoding="utf-8")
    print("\n" + text_report, flush=True)


def main(system="pcs", argv=None):
    parser = argparse.ArgumentParser(
        description=(
            f"Compare {system.upper()} dynamics derivatives: JAX custom off, "
            "JAX custom on, and explicit analytical API. CPU float64, matched "
            "PCS physical setup; compilation excluded. Prints timing tables "
            "and saves one PNG/SVG graph per workload plus raw JSON/CSV. "
            "Run directly; not collected by normal pytest runs."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New result directory; defaults to a timestamped benchmark_results directory",
    )
    parser.add_argument(
        "--report-only",
        type=Path,
        help="Regenerate tables and graphs from an existing results.json without rerunning JAX",
    )
    parser.add_argument(
        "--segment-counts",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8, 16, 32],
        help="Segment counts to benchmark",
    )
    parser.add_argument("--queries", nargs="+", choices=QUERIES, default=list(QUERIES))
    parser.add_argument("--rollout-steps", type=int, default=8)
    parser.add_argument("--rollout-dt", type=float, default=1e-4)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--calls-per-sample", type=int, default=5)
    parser.add_argument("--rtol", type=float, default=1e-7)
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--order-offset", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.system = system
    args.setup = "pcs-matched"
    if args.report_only is not None:
        document = json.loads(args.report_only.read_text())
        if document["system"] != system:
            parser.error("The result file belongs to the other model")
        make_report(args.report_only, document)
        return int(
            bool(document["failures"])
            or any(not r["agreement_passed"] for r in document["results"])
        )
    if args.output is None:
        from datetime import datetime

        destination = (
            args.output_dir
            or ROOT
            / "benchmark_results"
            / system
            / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        args.output = destination.resolve() / "results.json"
    del args.output_dir
    del args.report_only
    if (
        min(
            *args.segment_counts,
            args.repeats,
            args.calls_per_sample,
            args.rollout_steps,
        )
        < 1
        or args.warmups < 0
    ):
        parser.error("Sizes and timing counts must be positive, warmups nonnegative")
    if not all(
        math.isfinite(x) and x > 0
        for x in (args.rtol, args.atol, args.timeout, args.rollout_dt)
    ):
        parser.error("Tolerances and timeout must be finite and positive")
    if args.worker is not None:
        args.worker_output.write_text(json.dumps(worker(args)))
        return 0
    if (
        args.output.suffix != ".json"
        or args.output.exists()
        or args.output.with_suffix(".csv").exists()
    ):
        parser.error("Choose a new .json output path")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot  # noqa: F401
    except ImportError:
        parser.error(
            "Plotting requires matplotlib; install the project's test dependencies"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    source_files = (*SHARED_SOURCE_FILES, *MODEL_SOURCE_FILES[args.system])
    document = {
        "protocol": f"{args.system}-five-workloads-three-routes-v4",
        "system": args.system,
        "explicit_semantics": {
            "jvp": "explicit state Jacobian times direction",
            "vjp": "explicit transposed state Jacobian times cotangent",
            "jacfwd": "explicit full state-Jacobian API",
            "jacrev": "same explicit full state-Jacobian API; not a separate reverse-mode implementation",
            "rollout_gradient": "discrete adjoint through Euler steps using explicit state/input Jacobians; gradients with respect to initial state and controls",
        },
        "source_commit": revision,
        "source_sha256": {name: file_hash(ROOT / name) for name in source_files},
        "runner_sha256": file_hash(__file__),
        "settings": {
            k: v
            for k, v in vars(args).items()
            if k not in ("output", "worker", "worker_output", "order_offset")
        },
        "model": {
            "system": args.system,
            "setup": args.setup,
            "strain_basis_order": 0,
            "fixed_base": True,
            "all_six_strains_active": True,
            "gauss_points": 5,
            "state_noise": 1e-3,
            "seed": 0,
            "control": "zero",
            "physical_parameters": "fixed",
            "physical_setup": {
                "segment_length_m": 0.1,
                "radius_m": 0.02,
                "density_kg_m3": 1050.0,
                "young_modulus_pa": 6.0e5,
                "shear_modulus_pa": 2.5e5,
                "material_damping_coefficient": 5.0e-4,
                "reference_strain": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                "gravity_m_s2": [0.0, 0.0, -9.81],
                "base_pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                "rotational_basis_scaled_by_length": False,
            }
            if args.system == "pcs" or args.setup == "pcs-matched"
            else "standard GVS factory",
            "precision": "float64",
            "backend": "cpu",
        },
        "results": [],
        "failures": [],
    }
    write_results(args.output, document)
    case_index = 0
    for n in sorted(set(args.segment_counts)):
        for query in dict.fromkeys(args.queries):
            print(
                f"{args.system.upper()} N={n} {query}: explicit / JAX default / JAX custom",
                flush=True,
            )
            destination = args.output.parent / "worker_result.json"
            command = [
                sys.executable,
                str(
                    ROOT
                    / "tests"
                    / "systems"
                    / f"benchmark_{system}_derivative_methods.py"
                ),
                "--worker",
                str(n),
                query,
                "--worker-output",
                str(destination.resolve()),
                "--output",
                str(args.output.resolve()),
                "--order-offset",
                str(case_index % 3),
            ]
            case_index += 1
            for name in (
                "warmups",
                "repeats",
                "calls_per_sample",
                "rtol",
                "atol",
                "rollout_steps",
                "rollout_dt",
            ):
                command += ["--" + name.replace("_", "-"), str(getattr(args, name))]
            try:
                result = subprocess.run(
                    command, capture_output=True, text=True, timeout=args.timeout
                )
                if result.returncode:
                    raise RuntimeError(result.stderr[-12000:])
                row = json.loads(destination.read_text())
                document["results"].append(row)
                print(
                    "  "
                    + "; ".join(
                        f"{name}: {values['median_s'] * 1000:.3f} ms"
                        for name, values in row["methods"].items()
                    )
                    + f"; agreement={row['agreement_passed']}",
                    flush=True,
                )
            except (
                RuntimeError,
                subprocess.TimeoutExpired,
                json.JSONDecodeError,
            ) as exc:
                document["failures"].append(
                    {"segments": n, "query": query, "error": str(exc)}
                )
                print(f"  FAILED: {exc}", flush=True)
            write_results(args.output, document)
    changed = [
        name
        for name, digest in document["source_sha256"].items()
        if file_hash(ROOT / name) != digest
    ]
    document["source_files_unchanged"] = not changed
    write_results(args.output, document)
    make_report(args.output, document)
    return int(
        bool(document["failures"])
        or bool(changed)
        or any(not r["agreement_passed"] for r in document["results"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
