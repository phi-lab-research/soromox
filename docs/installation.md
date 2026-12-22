# Installation

Use Python 3.11 or newer. The core package includes NumPy and supports
[physical modeling](user-guide/modeling/index.md) without either numerical
backend. The commands below install the version in your local checkout.

```bash
python -m pip install -e .
```

To install a published release, use `python -m pip install soromox`.
Features on the development branch can differ from the published package.

## Numerical backends

Choose the dependencies for the [first simulation](user-guide/quick-start.md).

=== "JAX"

    ```bash
    python -m pip install -e ".[jax]"
    ```

    Includes Diffrax integration and the shortest path routing solver.

=== "Warp"

    ```bash
    python -m pip install -e ".[jax,warp]"
    ```

    The system classes call Warp from JAX. For native Warp kernels alone,
    install `python -m pip install -e ".[warp]"`.

Choose the execution device in [Devices and backends](user-guide/execution-devices-and-backends.md).

## Optional dependencies

### Rendering

The `rendering` extra installs visualization libraries independently of the
numerical backend. Renderer settings can be imported from `soromox.rendering`
with NumPy alone. Current system renderers still evaluate geometry using JAX.
Install both extras for these examples from a source checkout.

```bash
uv sync --extra jax --extra rendering
```

**Includes:**

- `matplotlib` - For 2D plotting and simple rendering of the backbone shape
- `open3d` - High-quality 3D visualization
- `viser` - Web-based interactive rendering
- `opencv-python` - 2D rendering for planar robots

!!! note "FFmpeg Video Encoding"
    Video output uses the `ffmpeg` executable. Install FFmpeg separately with
    your system package manager and ensure `ffmpeg` is available on `PATH`, for
    example with `brew install ffmpeg` on macOS or `sudo apt install ffmpeg` on
    Debian/Ubuntu. Some renderers fall back to image sequences or OpenCV video
    encoding when FFmpeg is unavailable.

!!! note "Open3D Compatibility"
    This checkout pins the immutable Open3D 0.20.0 release commit. On Ubuntu,
    macOS, and Windows, `uv sync --extra rendering` builds the patched source
    locally; the first build takes time and disk space. Ubuntu needs the
    documented compiler, Vulkan, Xvfb, and FFmpeg packages. macOS needs Xcode
    with its Metal Toolchain and Homebrew `cmake`, `ninja`, `openblas`,
    `glslang`, and `spirv-cross`. See the
    [build instructions](https://github.com/phi-lab-research/soromox/tree/main/third_party/open3d)
    for prerequisites, environment variables, cache controls, validation commands,
    and other platforms. On Ubuntu 26.04 x86-64, Python 3.11–3.14 pass real
    Vulkan image and MP4 export plus modern and animated viewers under Xvfb.
    Apple Silicon image, video, and modern-window checks pass with Python
    3.12–3.15. Native Windows builds are validated in CI. Plain
    `pip install soromox[rendering]` uses PyPI and does not include the required
    Open3D patches.

    If importing Open3D and PyTorch together on macOS causes an OpenMP error,
    see the [Open3D troubleshooting instructions](https://github.com/phi-lab-research/soromox/tree/main/third_party/open3d#macos-openmp-runtimes).

    The patched Open3D source build is required for all supported Python
    versions. In a source checkout, use `uv sync --extra jax --extra rendering`, or install
    the local build before the rendering extra with pip:

    ```bash
    python -m pip install ./third_party/open3d
    python -m pip install -e ".[jax,rendering]"
    ```

### Example dependencies

For the examples that use the rendering tools, install the patched Open3D build described above and run the following command in the checkout.

```bash
python -m pip install -e ".[examples]"
```

**Includes:**

- `ipython` - Enhanced interactive Python shell
- `matplotlib` - Publication-ready plotting and visualization
- `open3d` - High-quality 3D visualization
- `opencv-python` - Computer vision and image processing
- `optimistix` - Nonlinear solvers for root finding, minimization, fixed points, and least squares optimization in JAX
- `plotly` - Interactive plotting and visualization
- `seaborn` - Statistical data visualization
- `viser` - Web-based interactive rendering

### Development

For contributing to SoRoMoX:

```bash
python -m pip install -e ".[dev]"
```

**Includes:**

- `pytest` - Testing framework
- `ruff` - Fast Python linter and formatter
- `pre-commit` - Git hooks for code quality

### Documentation

To build documentation locally:

```bash
python -m pip install -e ".[docs]"
```

**Includes:**

- `zensical` - Documentation site generator
- `mkdocstrings-python` - API documentation generation

### Complete installation

Get everything at once:

```bash
python -m pip install -e ".[all]"
```

This installs the example, development, documentation and USD extras. GPU support depends on the JAX installation.

!!! tip "Using uv"
    All these options work with uv as well:
    ```bash
    uv sync --extra examples
    ```

---

## Verify the core installation

```python
from soromox.model import CrossSection

section = CrossSection.circular(radius=0.01)
assert section.dimensions == (0.01,)
```

Run the [Quick Start](user-guide/quick-start.md) to check your numerical
backend, or see the [API reference](api/overview.md) for individual modules.


## Troubleshooting

- If Python cannot find SoRoMoX, check the active environment with
  `python -m pip show soromox` and confirm that the Python version is at least 3.11.
- If JAX cannot find the GPU, start with the CPU example. Check
  [device selection](user-guide/execution-devices-and-backends.md#choosing-an-execution-device)
  before changing the backend.
- For questions about a particular setup, visit
  [Discussions](https://github.com/phi-lab-research/soromox/discussions)
  or [report an issue](https://github.com/phi-lab-research/soromox/issues).
