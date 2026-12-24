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
the `.venv` interpreter. The repository recommends the Python, Pylance, Ruff,
and mypy extensions. Pylance provides language navigation and completion; mypy is the
project's type-checking authority.

## Quality checks

Run the same checks locally that GitHub runs:

```bash
ruff format --check app tests tutorial.py
ruff check app tests tutorial.py
mypy app/bellatrex
pytest -q -m "not gui"
```

To apply safe automatic formatting and lint fixes:

```bash
ruff check --fix app tests tutorial.py
ruff format app tests tutorial.py
```

Ruff owns formatting, linting and import sorting, and mypy owns type
checking. Their shared configuration lives in `pyproject.toml`.

The development extra also installs pre-commit. Enable the commit and push hooks once
per clone, then run either stage against the whole tree whenever needed:

```bash
pre-commit install
pre-commit run --all-files
pre-commit run --all-files --hook-stage pre-push
```

Ruff and mypy run before each commit. The longer non-GUI pytest suite runs before
each push. The hooks use the active development environment, which keeps their dependency
versions aligned with `pyproject.toml`.

## Releasing

Every push to `dev` publishes a development build to TestPyPI. Check the
release notes against the merged changes and finalize the corresponding
section of [CHANGELOG.md](CHANGELOG.md) before promoting `dev` to `main`.
The promotion PR runs the full test matrix.

After promotion, confirm that `origin/dev` still points to the tested commit.
Choose a stable version newer than the latest on PyPI. From the repository
root, replace `vX.Y.Z` with that version and run `bash scripts/release.sh vX.Y.Z`.
The helper fetches the remote branches, checks that `origin/main` contains
`origin/dev`, then creates and pushes an annotated tag on `origin/dev`.

`setuptools-scm` derives the package version from the tag. The `publish`
workflow checks the tag, version and README links before building the
distributions, publishing to PyPI and creating the GitHub release.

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
