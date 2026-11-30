"""Compare production GVS backends against an immutable previous source tree.

Each implementation/workload runs in a fresh process. CPU timings use one
pinned core; GPU timings use batched forward dynamics with the Warp backend.
Reports synchronized changing-state timings, executable buffers, host peak RSS
and GPU allocator/whole-process reservations. Requires --baseline-root pointing
to an extracted previous revision (for example, a git archive of origin/main).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import selectors
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Keep the monitoring parent free of JAX and its thread pools.
CASES = (
    "constant",
    "order3",
    "three_links",
    "eight_links",
    "mixed",
    "floating_full",
    "wide_full",
    "long16",
    "long32",
    "long64",
)
ROOT = Path(__file__).resolve().parents[2]


def emit(stage, **values):
    print(json.dumps({"stage": stage, **values}), flush=True)


def worker(args):
    source = args.baseline_root if args.implementation == "current" else ROOT
    sys.path.insert(0, str(source / "src"))
    if args.device == "cpu":
        os.sched_setaffinity(0, {args.cpu})
    gpu_before = None
    if args.device == "gpu":
        gpu_before = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,power.draw",
                "--format=csv",
            ],
            text=True,
        )
    emit("setup")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmark_gvs_recursive import CASES as MODEL_CASES
    from benchmark_gvs_recursive import compile_loop, make_model, state

    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    expected_device = "cpu" if args.device == "cpu" else "gpu"
    if jax.default_backend() != expected_device:
        raise RuntimeError(f"Expected {expected_device}; got {jax.default_backend()}")
    MODEL_CASES.update(
        long16=(16, 2, 7, False, False),
        long32=(32, 2, 7, False, False),
        long64=(64, 1, 5, False, False),
    )
    model = make_model(args.case)
    q, v = state(model)

    def scalar(q, v):
        if args.operation == "terms":
            return model.dynamics_terms(q, v, backend=args.backend)
        return model.forward_dynamics(0.0, model.pack_state(q, v), backend=args.backend)

    base = scalar
    if args.device == "gpu":
        row = jnp.arange(args.batch, dtype=jnp.float64)[:, None]
        qc = jnp.arange(q.size)[None] * 0.17
        vc = jnp.arange(v.size)[None] * 0.11
        q = q[None] + 0.003 * (jnp.sin(row * 0.013 + qc) - jnp.sin(qc))
        v = v[None] + 0.006 * (jnp.cos(row * 0.019 + vc) - jnp.cos(vc))
        base = jax.vmap(scalar)

    tq = jnp.cos(jnp.arange(q.size) + 0.2) / jnp.sqrt(q.size)
    tv = jnp.sin(jnp.arange(v.size) + 0.4) / jnp.sqrt(v.size)
    output_shapes = jax.eval_shape(base, q, v)
    cotangent = jax.tree.map(
        lambda x: jnp.sin(jnp.arange(x.size).reshape(x.shape) + 0.7) / jnp.sqrt(x.size),
        output_shapes,
    )
    if args.mode == "primal":
        fn = base
    elif args.mode == "jvp":

        def fn(q, v):
            return jax.jvp(base, (q, v), (tq, tv))
    else:

        def fn(q, v):
            value, pullback = jax.vjp(base, q, v)
            return value, pullback(cotangent)

    emit("scalar_compile")
    start = time.perf_counter()
    compiled = jax.jit(fn).lower(q, v).compile()
    compile_seconds = time.perf_counter() - start

    def memory(executable):
        analysis = executable.memory_analysis()
        fields = (
            "argument_size_in_bytes",
            "output_size_in_bytes",
            "temp_size_in_bytes",
            "alias_size_in_bytes",
            "generated_code_size_in_bytes",
        )
        result = {field: int(getattr(analysis, field)) for field in fields}
        result["buffer_total_bytes"] = (
            result["argument_size_in_bytes"]
            + result["output_size_in_bytes"]
            + result["temp_size_in_bytes"]
            - result["alias_size_in_bytes"]
        )
        return result

    scalar_memory = memory(compiled)
    emit("scalar_execution")
    snapshots = []
    # Include a second state so the comparison is not confined to one point.
    for scale in (1.0, 0.7):
        value = jax.block_until_ready(compiled(q * scale, v * scale))
        snapshots.extend(np.asarray(x) for x in jax.tree.leaves(value))
    np.savez(args.output.with_suffix(".npz"), *snapshots)
    scalar_samples = []
    for _ in range(3):
        jax.block_until_ready(compiled(q, v))
    for _ in range(0 if args.paired else args.repeats):
        start = time.perf_counter_ns()
        for _ in range(10):
            jax.block_until_ready(compiled(q, v))
        scalar_samples.append((time.perf_counter_ns() - start) / 10 / 1000)
    emit("loop_compile")
    loop, loop_compile_seconds = compile_loop(fn, q, v, args.iterations)
    loop_memory = memory(loop)
    emit("loop_execution")
    for _ in range(3):
        jax.block_until_ready(loop(q, v))
    samples = []
    if args.paired:
        emit("timing_ready")
    for _ in range(args.repeats):
        if args.paired and input() != "run":
            raise RuntimeError("Expected paired timing request")
        start = time.perf_counter_ns()
        result = jax.block_until_ready(loop(q, v))
        sample = (time.perf_counter_ns() - start) / args.iterations / 1000
        samples.append(sample)
        if args.paired:
            emit("sample", microseconds=sample)
    if args.paired and input() != "finish":
        raise RuntimeError("Expected paired timing completion")
    if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(result)):
        raise AssertionError("Non-finite benchmark output")
    gpu_memory = None
    if args.device == "gpu":
        # These reservations include the CUDA context, libraries, compiled code
        # and all executables in this fresh worker; they are not buffer totals.
        process_memory = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        reserved = [
            int(line.split(",")[1])
            for line in process_memory.splitlines()
            if int(line.split(",")[0]) == os.getpid()
        ]
        gpu_memory = {
            "process_reserved_mib_after_execution": reserved,
            "jax_allocator_stats": jax.devices()[0].memory_stats(),
        }
    record = {
        "case": args.case,
        "backend": args.backend,
        "batch": args.batch,
        "paired_timing": args.paired,
        "gpu_memory": gpu_memory,
        "gpu_before_worker": gpu_before,
        "source_sha256": {
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in (
                "src/soromox/systems/gvs/core.py",
                "src/soromox/systems/gvs/recursive.py",
                "src/soromox/execution/warp/gvs/chain.py",
                "src/soromox/execution/warp/gvs/floating_chain.py",
                "src/soromox/execution/warp/gvs/recursive.py",
                "src/soromox/execution/warp/gvs/projection.py",
                "src/soromox/execution/config.py",
            )
            if (source / name).exists()
        },
        "source_root": str(source),
        "operation": args.operation,
        "mode": args.mode,
        "implementation": args.implementation,
        "dofs": model.num_velocities,
        "warp_block_dim": model.backend_params.warp_block_dim,
        "segments": model.num_segments,
        "quadrature": [s.num_gauss_points for s in model.structure.segments],
        "compile_seconds": compile_seconds,
        "loop_compile_seconds": loop_compile_seconds,
        "loop_us": statistics.median(samples),
        "samples_us": samples,
        "call_us": statistics.median(scalar_samples) if scalar_samples else None,
        "call_samples_us": scalar_samples,
        "scalar_memory": scalar_memory,
        "loop_memory": loop_memory,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "jax": jax.__version__,
        "device": str(jax.devices()[0]),
        "affinity": sorted(os.sched_getaffinity(0)),
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    emit("done")


def run_worker(args, case, operation, mode, implementation, directory):
    output = directory / f"{case}-{operation}-{mode}-{implementation}.json"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--baseline-root",
        str(args.baseline_root),
        "--device",
        args.device,
        "--backend",
        args.backend,
        "--batch",
        str(args.batch),
        "--case",
        case,
        "--operation",
        operation,
        "--mode",
        mode,
        "--implementation",
        implementation,
        "--iterations",
        str(args.iterations),
        "--repeats",
        str(args.repeats),
        "--cpu",
        str(args.cpu),
        "--output",
        str(output),
    ]
    stage = "startup"
    rss = {}
    started = time.perf_counter()
    with output.with_suffix(".log").open("w+") as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        try:
            while process.poll() is None:
                for key, _ in selector.select(timeout=0.005):
                    line = key.fileobj.readline()
                    if line and line.startswith(b'{"stage":'):
                        stage = json.loads(line)["stage"]
                try:
                    resident = int(
                        Path(f"/proc/{process.pid}/statm").read_text().split()[1]
                    ) * os.sysconf("SC_PAGE_SIZE")
                    stats = rss.setdefault(
                        stage, {"first_bytes": resident, "peak_bytes": 0}
                    )
                    stats["peak_bytes"] = max(stats["peak_bytes"], resident)
                except FileNotFoundError:
                    pass
                if time.perf_counter() - started > args.worker_timeout:
                    process.kill()
                    raise TimeoutError(f"Worker exceeded {args.worker_timeout}s")
            if process.returncode:
                errors.seek(0)
                raise RuntimeError(errors.read()[-12000:])
        finally:
            selector.close()
            process.stdout.close()
            if process.poll() is None:
                process.kill()
            process.wait()
    record = json.loads(output.read_text())
    record["sampled_rss_by_stage"] = rss
    record["worker_wall_seconds"] = time.perf_counter() - started
    return record, output.with_suffix(".npz")


def assert_exclusive_gpu_workers(allowed_pids):
    """Reject shared-GPU timings; this benchmark requires an idle GPU host."""
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    active = {
        int(line.strip()) for line in output.splitlines() if line.strip().isdigit()
    }
    unexpected = active - set(allowed_pids)
    if unexpected:
        raise RuntimeError(
            f"Other GPU compute processes are active: {sorted(unexpected)}. "
            "Discard this timing pair and rerun when the GPU host is idle."
        )


def run_paired_workers(args, case, operation, mode, directory):
    """Keep source trees isolated while alternating samples at comparable load."""
    workers, logs, outputs = {}, {}, {}

    def await_stage(label, expected):
        process = workers[label]
        started = time.perf_counter()
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        try:
            while time.perf_counter() - started < args.worker_timeout:
                if selector.select(timeout=0.1):
                    line = process.stdout.readline()
                    if line.startswith(b'{"stage":'):
                        event = json.loads(line)
                        if event["stage"] == expected:
                            return event
                if process.poll() is not None:
                    logs[label].seek(0)
                    raise RuntimeError(
                        f"{label} exited before {expected}: "
                        + logs[label].read()[-12000:]
                    )
            raise TimeoutError(f"{label} exceeded timeout awaiting {expected}")
        finally:
            selector.close()

    try:
        for label in ("current", "recursive"):
            output = directory / f"{case}-{operation}-{mode}-{label}.json"
            outputs[label] = output
            logs[label] = output.with_suffix(".log").open("w+")
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--baseline-root",
                str(args.baseline_root),
                "--device",
                args.device,
                "--cpu",
                str(args.cpu),
                "--backend",
                args.backend,
                "--batch",
                str(args.batch),
                "--paired-gpu",
                "--case",
                case,
                "--operation",
                operation,
                "--mode",
                mode,
                "--implementation",
                label,
                "--iterations",
                str(args.iterations),
                "--repeats",
                str(args.repeats),
                "--output",
                str(output),
            ]
            workers[label] = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=logs[label],
                bufsize=0,
            )
        print(f"Preparing paired {case} batch {args.batch}", flush=True)
        for label in workers:
            await_stage(label, "timing_ready")
        if args.device == "gpu":
            assert_exclusive_gpu_workers(process.pid for process in workers.values())
        print(f"Timing paired {case} batch {args.batch}", flush=True)
        for repetition in range(args.repeats):
            order = (
                ("current", "recursive")
                if repetition % 2 == 0
                else ("recursive", "current")
            )
            for label in order:
                workers[label].stdin.write(b"run\n")
                workers[label].stdin.flush()
                await_stage(label, "sample")
        if args.device == "gpu":
            assert_exclusive_gpu_workers(process.pid for process in workers.values())
        for process in workers.values():
            process.stdin.write(b"finish\n")
            process.stdin.flush()
        for label, process in workers.items():
            await_stage(label, "done")
            if process.wait(timeout=30):
                raise RuntimeError(f"{label} failed after timing")
        return (
            {label: json.loads(path.read_text()) for label, path in outputs.items()},
            {label: path.with_suffix(".npz") for label, path in outputs.items()},
        )
    finally:
        for process in workers.values():
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()
        for log in logs.values():
            log.close()


def compare(left, right, operation, *, batched=False):
    import numpy as np

    relative_tolerance = 1.0e-8 if operation == "terms" else 1.0e-7
    leaves = []
    with np.load(left) as a, np.load(right) as b:
        assert a.files == b.files
        for name in a.files:
            x, y = a[name], b[name]
            if batched:
                x = x.reshape(x.shape[0], -1)
                y = y.reshape(y.shape[0], -1)
                difference = np.linalg.norm(x - y, axis=1)
                norm = np.linalg.norm(x, axis=1)
                size = x.shape[1]
            else:
                difference = np.linalg.norm((x - y).ravel())
                norm = np.linalg.norm(x.ravel())
                size = x.size
            tolerance = 1.0e-10 * np.sqrt(size) + relative_tolerance * norm
            leaves.append(
                {
                    "max_abs_error": float(np.max(np.abs(x - y))),
                    "relative_l2_error": float(
                        np.max(difference / np.maximum(norm, 1.0e-30))
                    ),
                    "passed": bool(
                        np.all(np.isfinite(difference) & (difference <= tolerance))
                    ),
                }
            )
    return {
        "passed": all(leaf["passed"] for leaf in leaves),
        "relative_l2_tolerance": relative_tolerance,
        "per_environment": batched,
        "absolute_rms_tolerance": 1.0e-10,
        "leaf_order": "state 1 then state 2; primal leaves then derivative leaves",
        "leaves": leaves,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--backend", choices=("jax", "warp"), default="jax")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument(
        "--paired",
        "--paired-gpu",
        dest="paired",
        action="store_true",
        help="Prepare both workers, then alternate synchronized timing samples",
    )
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument(
        "--operations",
        nargs="+",
        choices=("terms", "forward"),
        default=["terms", "forward"],
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("primal", "jvp", "vjp"),
        default=["primal", "jvp", "vjp"],
    )
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--worker-timeout", type=int, default=900)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument(
        "--operation", choices=("terms", "forward"), help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--mode", choices=("primal", "jvp", "vjp"), help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--implementation", choices=("current", "recursive"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.iterations < 1 or args.repeats < 1:
        parser.error("iterations and repeats must be positive")
    args.baseline_root = args.baseline_root.resolve()
    if args.device == "gpu" and args.modes != ["primal"] and not args.worker:
        parser.error("GPU benchmark requires --modes primal")
    if args.worker:
        worker(args)
        return
    sources = (
        "src/soromox/systems/gvs/core.py",
        "src/soromox/systems/gvs/recursive.py",
        "tools/benchmarks/benchmark_gvs_recursive.py",
        "src/soromox/execution/warp/gvs/chain.py",
        "src/soromox/execution/warp/gvs/floating_chain.py",
        "src/soromox/execution/warp/gvs/recursive.py",
        "src/soromox/execution/warp/gvs/projection.py",
        "src/soromox/execution/warp/gvs/operands.py",
        "src/soromox/execution/config.py",
        "tools/benchmarks/benchmark_gvs_production.py",
    )
    environment = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in sources
        },
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "python": platform.python_version(),
        "cpu_core": args.cpu if args.device == "cpu" else None,
        "backend": args.backend,
        "batch": args.batch,
        "paired_timing": args.paired,
        "baseline_root": str(args.baseline_root),
        "baseline_sha256": {
            name: hashlib.sha256((args.baseline_root / name).read_bytes()).hexdigest()
            for name in sources
            if (args.baseline_root / name).exists()
        },
        "gpu": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,driver_version",
                "--format=csv",
            ],
            text=True,
        )
        if args.device == "gpu"
        else None,
        "float64": True,
        "iterations": args.iterations,
        "repeats": args.repeats,
        "rss_sample_period_seconds": 0.005,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "persistent_compilation_cache": False,
    }
    data = {"environment": environment, "results": []}
    if args.resume and args.output.exists():
        data = json.loads(args.output.read_text())
        if data["environment"] != environment:
            raise ValueError("Resume requires identical sources and environment")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gvs-ad-benchmark-") as temporary:
        for case in args.cases:
            for operation in args.operations:
                for mode in args.modes:
                    key = {"case": case, "operation": operation, "mode": mode}
                    if any(
                        all(r[k] == v for k, v in key.items()) for r in data["results"]
                    ):
                        continue
                    records, snapshots = {}, {}
                    # Alternate which implementation gets the first process.
                    order = (
                        ("current", "recursive")
                        if len(data["results"]) % 2 == 0
                        else ("recursive", "current")
                    )
                    if args.paired:
                        records, snapshots = run_paired_workers(
                            args, case, operation, mode, Path(temporary)
                        )
                    else:
                        for implementation in order:
                            print(
                                f"Running {case} {operation} {mode} {implementation}",
                                flush=True,
                            )
                            records[implementation], snapshots[implementation] = (
                                run_worker(
                                    args,
                                    case,
                                    operation,
                                    mode,
                                    implementation,
                                    Path(temporary),
                                )
                            )
                    validation = compare(
                        snapshots["current"],
                        snapshots["recursive"],
                        operation,
                        batched=args.device == "gpu",
                    )
                    result = {
                        **key,
                        "implementations": records,
                        "validation": validation,
                        "speedup": records["current"]["loop_us"]
                        / records["recursive"]["loop_us"],
                    }
                    data["results"].append(result)
                    args.output.write_text(json.dumps(data, indent=2) + "\n")
                    print(
                        f"Completed {case} {operation} {mode}: {result['speedup']:.2f}x; agreement={validation['passed']}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
