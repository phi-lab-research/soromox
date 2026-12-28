"""Measure Warp model replacement latency and rollout performance.

Run from the checkout with the Warp extra, for example
`python -m tools.benchmarks.benchmark_model_replacement --device cuda:0`.
The default cases compare mass updates and velocity resets with model replacements.
Use --topology --worlds 256 --models 64 --capture-steps 2 to include graph capture.
Use --rollout rod --models 16 --steps 64 to time compatible GVS models.
Use --rollout after-replacement --models 256 --steps 8 to time rollouts after a replacement.
For first-use compilation, start a fresh process with an empty WARP_CACHE_PATH.
Warp module times are included in each phase and reported separately when logged.
"""

import argparse
import gc
import json
import re
from collections.abc import Callable
from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict
from io import StringIO
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
import warp as wp

from soromox import ModelRuntime, SemiImplicitEuler
from soromox.execution.warp import api, capture
from soromox.model import GVS, Model
from soromox.model.presets import pendulum
from tests.cases.mechanisms import filtered_flexor


def measure_first_step(device: str, case: str, repeats: int) -> dict:
    """Time a parameter change, state reset or model replacement through the next step.

    Args:
        device: Warp device alias.
        case: Operation applied to world 3.
        repeats: Timed independent runs after warmup.

    Returns:
        Latency, throughput, persistent field bytes, staging and reuse counters.
    """
    a = pendulum(lengths=(0.4,), masses=(1.0,)).build()
    b = pendulum(lengths=(0.4,), masses=(2.0,)).build()
    c = pendulum(lengths=(0.4,), masses=(3.0,)).build()
    rod = _rod()
    compatible = pendulum(lengths=(0.4,), masses=(1.5,)).build()
    samples = []
    for iteration in range(repeats + 1):
        run = ModelRuntime.from_models(
            [a, b, a, c, a], backend="warp", device=device, dtype="float64"
        )
        p, x, u = run.parameters(), run.allocate_state(), run.control()
        solver = run.integrator(SemiImplicitEuler(), dt=1e-4)
        solver.step(p, x, u)
        wp.synchronize_device(device)
        start = perf_counter()
        result = None
        if case == "mass_update":
            p[c][c.spec.root].assign(mass=run.import_arrays(np.array([2.0])))
        elif case == "velocity_reset":
            x.world(3).assign(v=run.import_arrays(np.array([[0.0]])))
        else:
            replacement = {
                "compatible_replacement": compatible,
                "new_layout_replacement": rod,
                "capacity_overflow": b,
            }[case]
            result = run.replace_models({3: replacement}, p, x, u)
            run, p, x, u = result.runtime, result.params, result.state, result.control
            solver = run.integrator(SemiImplicitEuler(), dt=1e-4)
        solver.step(p, x, u)
        wp.synchronize_device(device)
        if iteration:
            samples.append(perf_counter() - start)
    info = (
        asdict(result.stats)
        if result
        else {
            "storage_bytes": sum(
                a.capacity for data in (p, x, u) for a in data._leaves.values()
            ),
            "staging_bytes": 0,
        }
    )
    return dict(
        case=case,
        device=device,
        repeats=repeats,
        p50_ms=float(np.median(samples) * 1000),
        p95_ms=float(np.percentile(samples, 95) * 1000),
        worlds_per_second=5 * repeats / sum(samples),
        **info,
    )


def _rod() -> Model:
    """Build the same deformable model for replacement and rollout trials.

    Returns:
        A filtered tendon drive with one first order bending basis.
    """
    return filtered_flexor().build(
        spatial_discretization=GVS.legendre(order=1, strain_components=("kappa_z",))
    )


def measure_rollout(
    device: str, repeats: int, worlds: int, models: int, case: str, steps: int
) -> dict:
    """Time complete calls with endpoint saves and with every step saved.

    Args:
        device: Warp device alias.
        repeats: Timed trials after three warmup calls per schedule.
        worlds: Number of worlds.
        models: Number of independent builds before any replacement.
        case: Rigid pendulums, GVS rods or pendulums after one model replacement.
        steps: Integration steps per call.

    Returns:
        Synchronized wall time percentiles in milliseconds for each schedule.
    """
    pool = [
        _rod()
        if case == "rod"
        else pendulum(lengths=(0.4,), masses=(1.0 + 0.001 * i,)).build()
        for i in range(models)
    ]
    run = ModelRuntime.from_models(
        [pool[i % models] for i in range(worlds)],
        backend="warp",
        device=device,
        dtype="float64",
    )
    params, state, control = run.parameters(), run.allocate_state(), run.control()
    if case == "after-replacement":
        replacement = pendulum(lengths=(0.4, 0.4), masses=(1.0, 1.0)).build()
        assignment = run.replace_models(
            {worlds // 2: replacement}, params, state, control
        )
        run, params, state, control = (
            assignment.runtime,
            assignment.params,
            assignment.state,
            assignment.control,
        )
    dt = 0.0001
    solver = run.integrator(SemiImplicitEuler(), dt=dt)
    duration = steps * dt
    results = {
        "device": device,
        "case": case,
        "worlds": worlds,
        "models": models,
        "steps": steps,
        "repeats": repeats,
    }
    for name, save_dt in (("endpoint_ms", None), ("every_step_ms", dt)):
        for _ in range(3):
            result = solver.rollout(
                params, state, control, duration=duration, save_dt=save_dt
            )
        wp.synchronize_device(device)
        gc.collect()
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            result = solver.rollout(
                params, state, control, duration=duration, save_dt=save_dt
            )
            wp.synchronize_device(device)
            samples.append(1000 * (perf_counter() - start))
        for model in run.groups:
            np.testing.assert_allclose(
                result.continuation.state[model].time.numpy(), duration, rtol=1e-8
            )
        results[name] = dict(
            zip(
                ("p25", "median", "p75", "p95"),
                np.percentile(samples, (25, 50, 75, 95)).tolist(),
                strict=True,
            )
        )
    return results


def measure_topology(
    device: str,
    repeats: int,
    worlds: int,
    models: int,
    layouts: int,
    capture_steps: int,
    rod: bool,
    prewarm: bool,
) -> dict:
    """Time a topology change from model construction through the first accepted step.

    Args:
        device: Warp device alias.
        repeats: Number of warm trials following the first use.
        worlds: Total number of world rows.
        models: Distinct initial builds distributed cyclically across worlds.
        layouts: Number of different initial serial link counts.
        capture_steps: Steps in the CUDA graph, or zero for an eager step.
        rod: Replace a rigid model with a deformable rod.
        prewarm: Prepare the destination kernel families before timing replacements.

    Returns:
        First use and warm latencies, including graph preparation and launch.
    """

    def build_replacement() -> Model:
        """Build the new mechanism.

        Returns:
            A GVS rod or a chain with one additional link.
        """
        if rod:
            return _rod()
        return pendulum(
            lengths=(0.4,) * (layouts + 1), masses=(1.0,) * (layouts + 1)
        ).build()

    def now() -> float:
        """Wait for the current device.

        Returns:
            Synchronized wall clock in milliseconds.
        """
        wp.synchronize_device(device)
        return perf_counter() * 1000

    def timed(function: Callable) -> Callable:
        """Collect host time spent preparing fixed step commands.

        Args:
            function: Binding, warmup or capture function.

        Returns:
            Wrapper accumulating durations across both step directions.
        """

        def call(*args: Any, **kwargs: Any) -> Any:
            """Record one duration.

            Args:
                *args: Original positional arguments.
                **kwargs: Original keyword arguments.

            Returns:
                The wrapped result.
            """
            start = perf_counter()
            value = function(*args, **kwargs)
            phases[function.__name__] += (perf_counter() - start) * 1000
            return value

        return call

    builds = [
        pendulum(
            lengths=(0.4,) * (1 + i % layouts),
            masses=(1 + i / 1000,) * (1 + i % layouts),
        ).build()
        for i in range(models)
    ]
    initial = [builds[i % models] for i in range(worlds)]
    method = SemiImplicitEuler()
    world = worlds // 2
    wp.init()
    prep = now()
    if prewarm:
        target = initial.copy()
        target[world] = build_replacement()
        representative = ModelRuntime.from_models(
            target, backend="warp", device=device, dtype="float64"
        )
        api.warmup_kernels(representative.integrator(method, dt=1e-4))
    warmup_ms = now() - prep if prewarm else 0.0
    samples = []
    for _ in range(repeats + 1):
        run = ModelRuntime.from_models(
            initial, backend="warp", device=device, dtype="float64"
        )
        params, state, control = run.parameters(), run.allocate_state(), run.control()
        solver = run.integrator(method, dt=1e-4)
        if capture_steps:
            status = run.status()
            graph = solver.capture(
                params, state, control, steps=capture_steps, status=status
            )
            graph.launch()
            status.raise_if_failed()
        else:
            solver.step(params, state, control)
        phases = dict.fromkeys(("bind", "warmup", "_capture"), 0.0)
        with ExitStack() as stack:
            log = stack.enter_context(redirect_stdout(StringIO()))
            if capture_steps:
                for owner, name in (
                    (capture, "bind"),
                    (capture.BoundOperation, "warmup"),
                    (capture.BoundOperation, "_capture"),
                ):
                    stack.enter_context(
                        patch.object(owner, name, timed(getattr(owner, name)))
                    )
            start = now()
            replacement = build_replacement()
            built = now()
            result = run.replace_models({world: replacement}, params, state, control)
            replaced = now()
            solver = result.runtime.integrator(method, dt=1e-4)
            if capture_steps:
                status = result.runtime.status()
                graph = solver.capture(
                    result.params,
                    result.state,
                    result.control,
                    steps=capture_steps,
                    status=status,
                )
            ready = now()
            if capture_steps:
                graph.launch()
                status.raise_if_failed()
            else:
                solver.step(result.params, result.state, result.control)
            end = now()
        compiled = re.findall(r"took ([0-9.]+) ms +\(compiled\)", log.getvalue())
        samples.append(
            {
                "build": built - start,
                "replace": replaced - built,
                "setup": ready - replaced,
                "bind": phases["bind"],
                "warmup": phases["warmup"],
                "capture": phases["_capture"],
                "advance": end - ready,
                "total": end - start,
                "compiled_module_load": sum(map(float, compiled)),
                "compiled_modules": len(compiled),
            }
        )
    warm = samples[1:]
    return {
        "device": device,
        "worlds": worlds,
        "models": models,
        "layouts": layouts,
        "rod": rod,
        "capture_steps": capture_steps,
        "repeats": repeats,
        "prewarm_ms": warmup_ms,
        "first_ms": samples[0],
        "median_ms": {k: float(np.median([row[k] for row in warm])) for k in warm[0]},
        "p95_ms": float(np.percentile([row["total"] for row in warm], 95)),
        "stats": asdict(result.stats),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=25)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--topology", action="store_true")
    mode.add_argument(
        "--rollout",
        choices=("rigid", "rod", "after-replacement"),
        help="Time repeated rollouts on rigid models, GVS rods or rigid models after replacing one pendulum with a two-link pendulum.",
    )
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--models", type=int, default=1)
    parser.add_argument("--layouts", type=int, default=1)
    parser.add_argument("--capture-steps", type=int, default=0)
    parser.add_argument("--rod", action="store_true")
    parser.add_argument("--prewarm", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.rollout:
        if not 1 <= args.models <= args.worlds or args.steps < 1:
            parser.error("require 1 <= models <= worlds and a positive step count")
        print(
            json.dumps(
                measure_rollout(
                    args.device,
                    args.repeats,
                    args.worlds,
                    args.models,
                    args.rollout,
                    args.steps,
                )
            )
        )
    elif args.topology:
        if not 1 <= args.layouts <= args.models <= args.worlds:
            parser.error("require 1 <= layouts <= models <= worlds")
        if args.capture_steps < 0 or (
            args.capture_steps and not args.device.startswith("cuda")
        ):
            parser.error("capture requires a CUDA device and a positive step count")
        print(
            json.dumps(
                measure_topology(
                    args.device,
                    args.repeats,
                    args.worlds,
                    args.models,
                    args.layouts,
                    args.capture_steps,
                    args.rod,
                    args.prewarm,
                )
            )
        )
    else:
        for case in (
            "mass_update",
            "velocity_reset",
            "compatible_replacement",
            "new_layout_replacement",
            "capacity_overflow",
        ):
            print(json.dumps(measure_first_step(args.device, case, args.repeats)))
