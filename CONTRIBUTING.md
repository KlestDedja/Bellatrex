# Contributing to Bellatrex (Draft)

## Development environment

Create a virtual environment (for example, named `.venv`) and activate it. For a lightweight setup
that can run the test suite:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e . pytest
```

For the complete maintainer environment, including coverage, notebook, formatting,
linting, and type-checking tools, install the development extra instead:

```bash
python -m pip install -e ".[dev]"
```

Installing the development extra is recommended but not required to open a pull request;
GitHub Actions runs the mandatory checks before changes can merge. In VS Code, select
the `.venv` interpreter. The repository recommends the Python, Pylance, Black, Ruff,
and mypy extensions. Pylance provides language navigation and completion; mypy is the
project's type-checking authority.

## Quality checks

Run the same checks locally that GitHub runs:

```bash
black --check app tests tutorial.py
ruff check app tests tutorial.py
mypy app/bellatrex
pytest -q -m "not gui"
```

To apply safe automatic formatting and lint fixes:

```bash
black app tests tutorial.py
ruff check --fix app tests tutorial.py
```

Black owns formatting, Ruff owns linting and import sorting, and mypy owns type
checking. Their shared configuration lives in `pyproject.toml`.

The development extra also installs pre-commit. Enable the commit and push hooks once
per clone, then run either stage against the whole tree whenever needed:

```bash
pre-commit install
pre-commit run --all-files
pre-commit run --all-files --hook-stage pre-push
```

Black, Ruff, and mypy run before each commit. The longer non-GUI pytest suite runs before
each push. The hooks use the active development environment, which keeps their dependency
versions aligned with `pyproject.toml`.

## Releasing

Pushing a tag starts the `publish` workflow (`.github/workflows/release.yaml`).
A development tag `vX.Y.Z.devN` publishes to **TestPyPI** and creates a GitHub
pre-release; a stable tag `vX.Y.Z` publishes to **PyPI** and creates a GitHub
release. Opening or merging a PR publishes nothing.

The workflow rejects a tag unless its commit is contained in `main` and
`app/bellatrex/__version__.py` equals the tag without its `v` prefix. A stable
version must also be newer than the latest one on PyPI. It then runs the full test
matrix, the GUI tests and the README link check before building and publishing.

Before tagging, merge a reviewed PR that sets `__version__`, and check the build
locally:

```bash
pip install build
python -m build --sdist --wheel
```

Then tag from an up-to-date `main`:

```bash
git switch main
git pull --ff-only
git tag vX.Y.Z.devN
git push origin vX.Y.Z.devN
```

`scripts/release.sh vX.Y.Z.devN` runs the same commands, and first commits a locally
edited `__version__.py` and pushes `main`; it does **not** edit the version string. A version already uploaded to TestPyPI or PyPI cannot be uploaded
again, so use the next unused `.devN` instead.

## Dead-code policy

Ruff blocks unused imports and unused local variables. Broader tools such as Vulture
are not blocking checks because Python callbacks, decorators, public APIs, and
dynamically registered GUI routes can look unused to static analysis. Use Vulture,
coverage reports, and editor reference searches as manual review aids before a
release or large refactor, and verify each candidate before deleting it.

## Removing release tags

From the repository root, remove a local tag with:

```bash
bash scripts/untag.sh v0.4.1
```

Remote tags are preserved by default. To also delete the tag from `origin`, opt in
explicitly:

```bash
bash scripts/untag.sh --remote v0.4.1
```

Missing tags are harmless; an error querying or updating `origin` returns a nonzero
exit status. This helper does not remove published packages or GitHub releases.
