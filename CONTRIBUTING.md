# Contributing to SoRoMoX

Thank you for helping improve SoRoMoX. This file covers the shortest path to a
working development checkout; the
[complete contributor guide](https://phi-lab-research.github.io/soromox/development/contributing/)
is the canonical reference for project conventions and workflows.

## Set up an editable checkout

```bash
git clone https://github.com/YOUR_USERNAME/soromox.git
cd soromox
python -m pip install -e ".[dev,docs,examples]"
pre-commit install
```

Using uv instead:

```bash
uv sync --extra dev --extra docs --extra examples
uv run pre-commit install
```

Paper experiments and their tests are maintained in
[soromox-paper-experiments](https://github.com/phi-lab-research/soromox-paper-experiments).

Target `release/0.9.0` for the refactoring PRs in
[#325](https://github.com/phi-lab-research/soromox/issues/325).
The [baselines](docs/development/refactoring-baselines.md) list the
independent checks and performance workloads.

## Validate a change

Run the checks relevant to your change before opening a pull request:

```bash
uv run --extra test-full pytest
uv run ruff format --check src tests examples
uv run ruff check src tests examples
uv run --extra docs zensical build --clean
```

See the [detailed contributor guide](docs/development/contributing.md) for code
style, tests and coverage, documentation authoring, extension points, and the
pull-request process.
