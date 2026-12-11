"""Physical parameter preparation agrees with independently rebuilt GVS models."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp
from numpy.testing import assert_allclose

from soromox.execution.warp.gvs import GVSDesignParameters
from soromox.systems import (
    GVS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
)
from soromox.systems.components import (
    IsotropicMaterialParams,
    LinearProfile,
    RodConstitutiveLaw,
    TorsionRodModel,
    TransverseShearRodModel,
)

jax.config.update("jax_enable_x64", True)


def make_design_model(geometry, scale):
    """Build a tapered two-segment model for physical-parameter checks.

    Args:
        geometry (str): Section/law case name, including effective-shear and hollow
            variants.
        scale (bool): Whether rotational strain bases are scaled by segment length.

    Returns:
        result (GVS): Canonical JAX GVS model with an internal active joint and unequal
            quadrature counts.
    """
    law = RodConstitutiveLaw()
    dims = {"radius": LinearProfile(0.018, 0.013)}
    constructor = LinkSpec.circular
    if geometry.startswith("rectangular"):
        constructor = LinkSpec.rectangular
        dims = {
            "height": LinearProfile(0.036, 0.029),
            "width": LinearProfile(0.025, 0.020),
        }
    elif geometry.startswith("elliptical"):
        constructor = LinkSpec.elliptical
        dims = {
            "semi_major": LinearProfile(0.018, 0.014),
            "semi_minor": LinearProfile(0.013, 0.010),
        }
    if "effective" in geometry or "hollow" in geometry:
        law = RodConstitutiveLaw(
            transverse_shear=TransverseShearRodModel.EFFECTIVE_AREA,
            torsion=TorsionRodModel.SAINT_VENANT,
        )
    elif geometry == "elliptical":
        law = RodConstitutiveLaw(torsion=TorsionRodModel.SAINT_VENANT)
    if "hollow" in geometry:
        dims["wall_thickness"] = LinearProfile(0.003, 0.002)
    segments = tuple(
        GVSSegment(
            link=constructor(
                length=length,
                density=1040.0,
                young_modulus=2.5e5,
                shear_modulus=9e4,
                material_damping_coefficient=0.02,
                reference_strain=[0, 0, 0, 1, 0, 0],
                constitutive_law=law,
                **dims,
            ),
            joint=JointSpec.revolute(axis="y", stiffness=[[0.1]], damping=[[0.01]])
            if i == 1
            else JointSpec.fixed(),
            strain_parameterization=FixedBasisStrainParameterization(
                family="legendre",
                components=(
                    "kappa_x",
                    "kappa_y",
                    "kappa_z",
                    "sigma_x",
                    "sigma_y",
                    "sigma_z",
                ),
                order=(0, 0, 0, 0, 0, 0),
            ),
            num_gauss_points=5 + 2 * i,
        )
        for i, length in enumerate((0.12, 0.09))
    )
    return GVS.from_segments(
        segments, scale_rotational_basis_by_length=scale, backend="jax"
    )


def reference(model, values):
    """Rebuild physical properties independently using canonical model updates.

    Args:
        model (GVS): Reference GVS topology and authored joint properties.
        values (dict[str, np.ndarray]): Mapping from physical parameter names to host arrays.

    Returns:
        result (tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]): Host-array tuple of
            weighted inertias, stiffness, damping and first-endpoint scaled basis
            values.
    """
    updated = model.update_link_params(
        length=jnp.asarray(values["length"]),
        density=jnp.asarray(values["density"]),
        cross_section_coefficients=jnp.asarray(values["cross_section_coefficients"]),
    )
    updated = updated.with_isotropic_material(
        IsotropicMaterialParams(
            young_modulus=jnp.asarray(values["young_modulus"]),
            shear_modulus=jnp.asarray(values["shear_modulus"]),
            material_damping_coefficient=jnp.asarray(values["material_damping"]),
        )
    )
    return (
        np.asarray(updated.weighted_inertias).reshape(
            -1, updated.weighted_inertias.shape[-1]
        ),
        np.asarray(updated.K),
        np.asarray(updated.D_active),
        np.asarray(updated.scaled_B_Z1_values).reshape(
            updated.num_segments * (updated.max_num_integration_points - 1), -1
        ),
    )


@pytest.mark.parametrize(
    "geometry",
    [
        "circular",
        "circular_effective",
        "circular_hollow",
        "rectangular",
        "rectangular_effective",
        "rectangular_hollow",
        "elliptical",
    ],
)
@pytest.mark.parametrize("scale", [False, True])
def test_physical_parameter_gradients(geometry, scale):
    """Compare prepared operands and physical gradients with rebuilt models.

    Args:
        geometry (str): Parametrized cross-section and constitutive-law case.
        scale (bool): Whether rotational basis scaling is enabled.

    Returns:
        result (None): Checks values and directional derivatives for all six
            geometry/material leaves.
    """
    model = make_design_model(geometry, scale)
    parameters = GVSDesignParameters(
        model,
        young_modulus=2.5e5,
        shear_modulus=9e4,
        material_damping=0.02,
        device=os.environ.get("GVS_AUTODIFF_DEVICE", "cpu"),
    )
    names = parameters.parameter_names[:6]
    values = {n: getattr(parameters, n).numpy().copy() for n in names}
    keys = ("weighted_masses", "stiffness", "damping", "link_basis_z1_values")
    with wp.Tape() as tape:
        prepared = parameters.prepare()
    expected = reference(model, values)
    rng = np.random.default_rng(37)
    seeds = [rng.normal(size=x.shape) / max(np.linalg.norm(x), 1e-12) for x in expected]
    for key, target in zip(keys, expected, strict=True):
        assert_allclose(getattr(prepared, key).numpy(), target, rtol=2e-10, atol=2e-11)
    tape.backward(
        grads={
            getattr(prepared, k): wp.array(
                seed, dtype=wp.float64, device=parameters.device
            )
            for k, seed in zip(keys, seeds, strict=True)
        }
    )
    for name in names:
        variable = getattr(parameters, name)
        direction = values[name] * rng.uniform(-1, 1, size=values[name].shape)
        analytical = np.sum(variable.grad.numpy() * direction)
        losses = []
        for sign in (-1, 1):
            perturbed = {**values, name: values[name] + sign * 1e-5 * direction}
            losses.append(
                sum(
                    np.sum(x * seed)
                    for x, seed in zip(reference(model, perturbed), seeds, strict=True)
                )
            )
        assert_allclose(
            analytical, (losses[1] - losses[0]) / 2e-5, rtol=3e-5, atol=2e-7
        )


def test_invalid_physical_dimensions_are_rejected():
    """Reject a wall thickness that closes the section cavity.

    Returns:
        result (None): Asserts that physical validation raises ValueError.
    """
    model = make_design_model("circular_hollow", False)
    parameters = GVSDesignParameters(
        model, young_modulus=2.5e5, shear_modulus=9e4, material_damping=0.02
    )
    coefficients = parameters.cross_section_coefficients.numpy().copy()
    coefficients[:, 2:] = 0.1
    parameters.cross_section_coefficients.assign(coefficients)
    with pytest.raises(ValueError, match="cavity"):
        parameters.validate()


def test_full_inertia_inputs():
    """Check explicit sectional and tip-inertia preparation and gradients.

    Returns:
        result (None): Checks weighted inertia values and finite differences for inertia,
            length and density leaves.
    """
    model = make_design_model("circular", True)
    custom = np.asarray(model.inner_mass_matrices).copy()
    tip = np.tile(
        np.diag([1e-5, 2e-5, 3e-5, 0.01, 0.01, 0.01]), (model.num_segments, 1, 1)
    )
    model = model.update_link_params(
        sectional_inertia=jnp.asarray(custom), tip_inertia=jnp.asarray(tip)
    )
    parameters = GVSDesignParameters(
        model,
        young_modulus=2.5e5,
        shear_modulus=9e4,
        material_damping=0.02,
        device=os.environ.get("GVS_AUTODIFF_DEVICE", "cpu"),
    )
    with wp.Tape() as tape:
        prepared = parameters.prepare()
    expected = np.asarray(model.weighted_inertias).reshape(-1, 36)
    assert_allclose(prepared.weighted_masses.numpy(), expected, rtol=1e-12, atol=1e-14)
    seed = np.random.default_rng(74).normal(size=expected.shape)
    tape.backward(
        grads={
            prepared.weighted_masses: wp.array(
                seed, dtype=wp.float64, device=parameters.device
            )
        }
    )
    for name in ("sectional_inertia", "tip_inertia", "length", "density"):
        variable = getattr(parameters, name)
        original = variable.numpy().copy()
        direction = original * np.random.default_rng(75).uniform(
            -1, 1, size=original.shape
        )
        analytical = np.sum(variable.grad.numpy() * direction)
        losses = []
        for sign in (-1, 1):
            variable.assign(original + sign * 1e-5 * direction)
            losses.append(np.sum(parameters.prepare().weighted_masses.numpy() * seed))
        variable.assign(original)
        assert_allclose(
            analytical, (losses[1] - losses[0]) / 2e-5, rtol=1e-6, atol=1e-10
        )
