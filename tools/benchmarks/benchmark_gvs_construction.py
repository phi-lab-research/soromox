"""Measure synchronized construction of distinct GVS designs.

Run in separate processes against the baseline and candidate source trees.
Every timed build changes numeric geometry while keeping the structural layout.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path


def main() -> None:
    """Run the construction benchmark selected by command-line arguments.

    Args:
        None. Configuration is read from command-line arguments.

    Returns:
        None. Writes JSON timings to stdout and optionally to ``--json``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--models", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--arrays", type=Path)
    args = parser.parse_args()
    if args.models < 1 or args.repeats < 1:
        parser.error("--models and --repeats must be positive")
    os.environ["JAX_PLATFORMS"] = "cuda" if args.device == "gpu" else "cpu"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp
    import numpy as np

    from soromox.actuation import ThreadlikeActuator, ThreadlikeRouting
    from soromox.systems import (
        GVS,
        GVSSegment,
        JointSpec,
        LinearProfile,
        LinkSpec,
        StrainBasisSpec,
    )

    jax.config.update("jax_enable_x64", True)

    def build(index: int):
        """Construct a fresh three-segment, twelve-tendon robot.

        Args:
            index: Numeric variant; each build changes length, radius, density,
                material stiffness, and reference strain without changing topology.

        Returns:
            Fully initialized GVS model with 54 internal strain coordinates.
        """
        scale = 1.0 + 0.001 * index
        segments = tuple(
            GVSSegment(
                link=LinkSpec.circular(
                    length=0.1 * scale,
                    radius=LinearProfile(base=0.01 * scale, tip=0.009 * scale),
                    density=1000.0 * scale,
                    young_modulus=2e5 * scale,
                    shear_modulus=2e5 * scale / 2.9,
                    material_damping_coefficient=1000.0,
                    reference_strain=[0.0, 0.01 * index, 0.0, 1.0, 0.0, 0.0],
                ),
                joint=JointSpec.fixed(),
                basis=StrainBasisSpec(
                    type="legendre", strain_selector=[True] * 6, basis_order=[2] * 6
                ),
                num_gauss_points=17,
            )
            for _ in range(3)
        )
        actuators = tuple(
            ThreadlikeActuator.tendons(
                ThreadlikeRouting.linear(
                    intercept=jnp.asarray([0.0, y, z]),
                    slope=jnp.zeros(3),
                    start_segment_index=segment,
                    end_segment_index=segment,
                )
            )
            for segment in range(3)
            for y, z in [(0.004, 0), (-0.004, 0), (0, 0.004), (0, -0.004)]
        )
        return GVS.from_segments(
            segments,
            actuators=actuators,
            backend="warp",
            scale_rotational_basis_by_length=True,
        )

    started = time.perf_counter()
    robot = jax.block_until_ready(build(0))
    cold = time.perf_counter() - started
    batches = []
    for repeat in range(args.repeats):
        started = time.perf_counter()
        for lane in range(args.models):
            robot = jax.block_until_ready(build(1 + repeat * args.models + lane))
        batches.append(time.perf_counter() - started)
        print(f"Batch {repeat + 1}: {batches[-1]:.6f} s", flush=True)
    result = {
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
        "models_per_batch": args.models,
        "cold_model_seconds": cold,
        "batch_seconds": batches,
        "median_batch_seconds": statistics.median(batches),
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    if args.arrays:
        names = [
            "segment_lengths",
            "integration_points",
            "integration_weights",
            "B_joint",
            "B_Xs",
            "B_Z1",
            "B_Z2",
            "xi_ref_joint",
            "xi_ref_Xs",
            "xi_ref_Z1",
            "xi_ref_Z2",
            "mass_matrices",
            "K",
            "K_full",
            "D_full",
            "D_active",
            "young_stiffness_operator",
            "shear_stiffness_operator",
            "material_damping_operator",
            "weighted_inertias",
        ]
        np.savez(
            args.arrays, **{name: np.asarray(getattr(robot, name)) for name in names}
        )


if __name__ == "__main__":
    main()
