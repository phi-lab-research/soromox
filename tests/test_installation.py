"""Check public imports and the contents of isolated wheel installations.

Run as a script with Python -I and the selected extra to test without pytest.
"""

import subprocess
import sys
from importlib import import_module, metadata
from pathlib import Path

import soromox as smx
from soromox import model
from soromox.execution import GVSBackendParams
from soromox.rendering import RendererConfig

# Check the actual resolved environment, including transitive dependencies.
EXTRAS = {
    "core": set(),
    "test-core": {"pytest"},
    "jax": {"jax", "equinox", "scipy", "diffrax", "optimistix", "slsqp-jax"},
    "warp": {"warp-lang"},
    "usd": {"usd-core"},
}


def check_imports():
    """Exercise discovery and configuration in a fresh interpreter."""
    assert smx.__version__ == metadata.version("soromox")
    assert GVSBackendParams.__module__ == "soromox.execution.config"
    assert RendererConfig().geometry.num_points > 0
    assert not smx.custom_jvp_enabled()
    root = model.LinkSpec("base", mass=1.0, inertia_com=model.diagonal_inertia(1, 1, 1))
    rod = model.LinkSpec(
        "rod",
        length=0.2,
        density=1050.0,
        cross_section=model.CrossSection.circular(radius=0.01),
        material=model.IsotropicMaterial(2e6, 0.45),
    )
    spec = model.ModelSpec(root).attach(rod, parent=root.tip)
    span = model.Span(
        rod.base,
        rod.tip,
        routing=model.routing.PrescribedPath.linear(intercept_yz=(0.0, 0.0)),
    )
    spec = spec.with_actuators(
        model.ActuatorSpec(
            "pull",
            transmission=model.Tendon(span),
            model=model.DirectEffort(),
            command_filter=model.FirstOrderFilter(0.02),
        )
    )
    assert spec.root_joint.kind == "fixed"
    built = spec.build(spatial_discretization=model.GVS.legendre(order=0))
    assert built.link_layouts[1].spatial_discretization.basis.order == 0
    assert built.num_generalized_coordinates == built.num_generalized_velocities == 6
    assert len(built.link_layouts[1].quadrature.weights) == 5
    assert (
        built.num_control_inputs == built.num_actuator_states == built.num_efforts == 1
    )
    assert built[root:rod].q_indices == tuple(range(6))
    assert built.parameters[rod].density.owner is built
    assert built[spec.actuators].actuator_state_indices == (0,)
    forbidden = {
        "jax",
        "equinox",
        "diffrax",
        "warp",
        "scipy",
        "optax",
        "pxr",
        "slsqp_jax",
    }
    loaded = forbidden.intersection(sys.modules)
    assert not loaded, loaded


def test_imports_in_fresh_interpreter():
    """Run even if another test already initialized the numerical libraries."""
    subprocess.run([sys.executable, __file__], check=True)


def check_wheel(extra: str):
    """Validate each installation before explicitly loading its selected feature."""
    assert Path(smx.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    expected = EXTRAS[extra]
    tracked = set.union(
        *EXTRAS.values(),
        {
            "optax",
            "matplotlib",
            "open3d",
            "viser",
            "torch",
            "gymnasium",
            "stable-baselines3",
        },
    )
    installed = {
        dist.name.lower().replace("_", "-") for dist in metadata.distributions()
    }
    assert "numpy" in installed
    assert installed & tracked == expected, (installed & tracked, expected)
    if extra == "warp":
        import_module("soromox.execution.warp.rod.strain")
        import_module("soromox.execution.warp.mechanics.kernels.cuda.block_elimination")
        assert "warp" in sys.modules and "jax" not in sys.modules
    if extra == "jax":
        # These modules must also work as the first numerical import.
        for module in ("actuation", "execution.dispatch", "control", "systems"):
            subprocess.run(
                [sys.executable, "-I", "-c", f"import soromox.{module}"],
                check=True,
            )
        assert import_module("soromox.simulation").SemiImplicitEuler
        assert import_module("soromox.systems").GVS
        assert "warp" not in sys.modules
    if extra == "usd":
        import_module("pxr.Usd")


if __name__ == "__main__":
    check_imports()
    if len(sys.argv) > 1:
        check_wheel(sys.argv[1])
