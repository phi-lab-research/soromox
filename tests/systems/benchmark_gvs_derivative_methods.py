"""Benchmark GVS dynamics derivatives with the matched PCS physical setup.

Run directly (not part of normal pytest collection)::

    python tests/systems/benchmark_gvs_derivative_methods.py
    python tests/systems/benchmark_gvs_derivative_methods.py --output-dir results/gvs

Defaults: 1/2/4/8/16/32 segments and all five workloads (JVP, VJP, jacfwd,
jacrev, rollout gradient). Compares ordinary JAX, custom JAX rules and the
explicit analytical API. Writes five PNG/SVG graphs, printed/text timing
tables, and JSON/CSV raw results. See --help for timing and workload options.

The PCS companion owns the shared timing, accuracy checks and reporting.
GVS uses a constant Legendre basis with all six strains active, fixed joints,
five Gauss points and the exact same physical links as the PCS benchmark.
"""

from benchmark_pcs_derivative_methods import main, make_link_specs


def build_system(num_segments, gauss_points=5):
    """Construct fixed-base GVS with parameters matching the PCS comparison."""
    import jax.numpy as jnp

    from soromox.systems import GVS, GVSSegment, JointSpec, StrainBasisSpec

    return GVS.from_segments(
        [
            GVSSegment(
                link=link,
                joint=JointSpec.fixed(),
                basis=StrainBasisSpec(
                    type="legendre",
                    strain_selector=[1, 1, 1, 1, 1, 1],
                    basis_order=0,
                ),
                num_gauss_points=gauss_points,
            )
            for link in make_link_specs(num_segments)
        ],
        base_pose=jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        gravity=jnp.array([0.0, 0.0, -9.81]),
        scale_rotational_basis_by_length=False,
        backend="jax",
    )


if __name__ == "__main__":
    raise SystemExit(main("gvs"))
