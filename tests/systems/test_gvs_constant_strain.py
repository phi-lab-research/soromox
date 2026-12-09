"""Check structural dispatch and equality with general Magnus derivatives."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from soromox import custom_jvp_mode
from soromox.systems import GVS, GVSSegment, JointSpec, LinkSpec, StrainBasisSpec

jax.config.update("jax_enable_x64", True)


def model(family="legendre", order=0, scaled=False):
    """Build a curved, fully active link.

    Args:
        family: Strain basis family.
        order: Polynomial order.
        scaled: Whether angular bases scale with length.

    Returns:
        A GVS model with a constant reference strain.
    """
    return GVS.from_segments(
        [
            GVSSegment(
                link=LinkSpec.circular(
                    length=0.25,
                    radius=0.02,
                    density=980.0,
                    young_modulus=1e6,
                    shear_modulus=1e6 / 2.9,
                    material_damping_coefficient=10.0,
                    reference_strain=[0.1, -0.05, 0.02, 1.0, 0.01, 0.0],
                ),
                joint=JointSpec(type="fixed"),
                basis=StrainBasisSpec(
                    type=family, strain_selector=[1] * 6, basis_order=order
                ),
                num_gauss_points=5,
            )
        ],
        backend="jax",
        scale_rotational_basis_by_length=scaled,
    )


@pytest.mark.parametrize(
    "family,order,eligible",
    [
        ("legendre", 0, True),
        ("monomial", 0, True),
        ("chebyshev", 0, True),
        ("legendre", 1, False),
        ("gaussian", 0, False),
        ("imq", 0, False),
        ("fourier", 0, False),
    ],
)
def test_structural_eligibility(family, order, eligible):
    """Recognize only supported constant bases.

    Args:
        family: Basis family under test.
        order: Basis order.
        eligible: Expected dispatch decision.

    Returns:
        None.
    """
    assert model(family, order)._has_constant_link_strain() is eligible


@pytest.mark.parametrize("scaled", [False, True])
def test_constant_matches_general_and_parameter_directions(monkeypatch, scaled):
    """Compare full state Jacobians and physical-parameter JVPs across paths.

    Args:
        monkeypatch: Pytest class-method patch fixture.
        scaled: Whether to scale angular bases by link length.

    Returns:
        None.
    """
    m = model(scaled=scaled)
    y = m.pack_state(
        jnp.linspace(-1e-3, 1e-3, m.num_coordinates),
        jnp.linspace(1e-3, -1e-3, m.num_velocities),
    )
    u = jnp.zeros(m.num_actuators)

    def evaluate(m):
        """Evaluate state Jacobians and a reference-strain parameter direction.

        Args:
            m: GVS model with the selected derivative path.

        Returns:
            Primal, forward/reverse Jacobians, and parameter JVP.
        """

        def f(y):
            """Evaluate dynamics at a packed state.

            Args:
                y: Packed configuration and velocity.

            Returns:
                Packed state derivative.
            """
            return m.forward_dynamics(0.0, y, (u,))

        def parameter(ref):
            """Evaluate dynamics with updated reference strain.

            Args:
                ref: Per-link reference strain array.

            Returns:
                Packed state derivative.
            """
            params = eqx.tree_at(lambda p: p.link.reference_strain, m.params, ref)
            return m.with_params(params).forward_dynamics(0.0, y, (u,))

        with custom_jvp_mode(True):
            return (
                jax.jit(f)(y),
                jax.jit(jax.jacfwd(f))(y),
                jax.jit(jax.jacrev(f))(y),
                jax.jvp(
                    parameter,
                    (m.params.link.reference_strain,),
                    (jnp.ones_like(m.params.link.reference_strain) * 1e-3,),
                ),
            )

    fast = evaluate(m)
    monkeypatch.setattr(GVS, "_has_constant_link_strain", lambda self: False)
    general = evaluate(m)
    for a, b in zip(jax.tree.leaves(fast), jax.tree.leaves(general), strict=True):
        assert_allclose(a, b, rtol=1e-7, atol=2e-5)
