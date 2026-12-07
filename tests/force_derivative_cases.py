"""Small physical models shared by force derivative tests and benchmarks."""

import equinox as eqx
import jax.numpy as jnp

from soromox.actuation import ThreadlikeActuator, ThreadlikeImpedance, ThreadlikeRouting
from soromox.actuation.core import EffortModel
from soromox.actuation.friction import ThreadlikeFriction
from soromox.systems import (
    GVS,
    PCS,
    GVSSegment,
    JointSpec,
    LinkSpec,
    PCSStructure,
    StrainBasisSpec,
)


class NonlinearEffort(EffortModel):
    def effort(self, control, coordinate, velocity):
        return control**2 + 0.2 * coordinate + velocity**2


class NonlinearImpedance(ThreadlikeImpedance):
    def elastic_force(self, robot, q):
        return super().elastic_force(robot, q) + 0.1 * q**3


def build_model(family, kind, segments=2, *, full=False, varying=False, scaled=False):
    """Construct a fixed-base model with identity, routed, or mixed forces.

    Args:
        family: ``pcs`` or ``gvs``.
        kind: ``identity``, ``threadlike``, ``impedance``, ``mixed``, or ``empty``.
        segments: Number of continuum links.
        full: Whether all six constant strains are active.
        varying: Include varying strain bases and a moving joint for GVS.
        scaled: Whether GVS rotational bases scale with link length.

    Returns:
        Model with nonzero material damping and optional component forces.
    """
    links = [
        LinkSpec.circular(
            length=0.1 + 0.01 * i,
            radius=0.02,
            density=1000.0,
            young_modulus=2e3,
            shear_modulus=1e3,
            material_damping_coefficient=0.01,
            reference_strain=[0.02, -0.01, 0.03, 1.0, 0.01, -0.01],
        )
        for i in range(segments)
    ]
    routing = ThreadlikeRouting.linear(
        intercept=jnp.array([[0.0, 0.01, 0.002], [0.0, -0.012, 0.003]]),
        slope=jnp.array([[0.0, 0.002, -0.001], [0.0, -0.001, 0.002]]),
        start_segment_index=(0, segments - 1),
        end_segment_index=(segments - 1, segments - 1),
    )
    actuator = ThreadlikeActuator.tendons(routing)
    actuator = actuator.update_params(
        transmission=actuator.params.transmission.replace(
            coordinate_scale=jnp.array([-1.0, 0.3])
        )
    )
    actuators = (actuator,)
    passive = ()
    if kind in ("impedance", "mixed"):
        element = ThreadlikeImpedance(
            routing=routing,
            stiffness=jnp.array([10.0, 20.0]),
            damping=jnp.array([0.1, 0.2]),
            rest_length=jnp.array([0.09 * segments, 0.09]),
        )
        passive = (element,)
    if kind == "mixed":
        nonlinear = eqx.tree_at(
            lambda a: a._effort_model,
            ThreadlikeActuator.push_rods(routing),
            NonlinearEffort(),
        )
        friction = ThreadlikeActuator.tendons(
            routing, friction=ThreadlikeFriction.capstan(coefficient=0.2)
        )
        actuators += (nonlinear, friction)
        passive += (
            NonlinearImpedance(
                routing=routing,
                stiffness=jnp.array([3.0, 5.0]),
                damping=jnp.array([0.03, 0.02]),
                rest_length=jnp.array([0.1 * segments, 0.1]),
            ),
        )
    if kind == "identity":
        actuators, passive = None, ()
    elif kind == "empty":
        actuators, passive = (), ()
    if family == "pcs":
        selector = (
            None
            if full
            else jnp.tile(jnp.array([False, False, True, True, False, False]), segments)
        )
        model = PCS.from_links(
            links,
            structure=PCSStructure(num_gauss_points=5, strain_selector=selector),
            backend="jax",
            actuators=actuators,
            passive_elements=passive,
        )
    else:
        strain_selector = (
            ("kappa_x", "kappa_y", "kappa_z", "sigma_x", "sigma_y", "sigma_z")
            if full
            else ("kappa_z", "sigma_x")
        )
        model = GVS.from_segments(
            [
                GVSSegment(
                    link=link,
                    joint=JointSpec.spherical()
                    if varying and i == 1
                    else JointSpec.fixed(),
                    basis=StrainBasisSpec(
                        type="legendre",
                        strain_selector=strain_selector,
                        basis_order=[0, 0, 1 if varying else 0, 0, 0, 0],
                    ),
                    num_gauss_points=5 + 2 * (i % 2) if varying else 5,
                )
                for i, link in enumerate(links)
            ],
            backend="jax",
            actuators=actuators,
            passive_elements=passive,
            scale_rotational_basis_by_length=scaled,
        )
    return model


def inputs(model):
    """Return nonzero state, controls, and external effort for a fixed-base model."""
    q = jnp.linspace(-0.025, 0.035, model.num_coordinates)
    v = jnp.linspace(0.04, -0.03, model.num_velocities)
    u = jnp.linspace(0.03, 0.06, model.num_actuators)
    external = jnp.linspace(-0.01, 0.015, v.size)
    return q, v, u, external
