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

## Preparing the 0.4.1 release

The next test version is `0.4.1.dev3`, following `0.4.1.dev2` on `main`.
Development tags publish to **TestPyPI** and create a GitHub pre-release;
the stable `v0.4.1` tag publishes to **PyPI**. Opening or merging a PR does not
publish either version.

Before a tag is pushed:

1. Merge the reviewed fixes and version change into `main`. Keep the GUI rewrite
   separate for 0.5.0.
2. Run the quality checks above, the focused parser regressions with
   `python -m pytest -q tests/test_visualization.py`, and the relevant full test
   suite. Build the sdist and wheel with `python -m build --sdist --wheel`, then
   install and test the wheel in a separate environment.
3. Check that the chosen version has not already been uploaded to its package
   index and that its Git tag does not exist. Use the next unused `.devN` if a
   development version has already been published; do not delete/reuse tags or
   uploaded versions.
4. Verify that `app/bellatrex/__version__.py` exactly matches the tag without its
   `v` prefix. The release workflow also requires the tagged commit to be contained
   in `main`, including for development tags.

After the candidate PR is merged and these checks pass, publish the test version
from an up-to-date `main` checkout:

```bash
git switch main
git pull --ff-only
python -c "import runpy; print(runpy.run_path('app/bellatrex/__version__.py')['__version__'])"
git tag v0.4.1.dev3
git push origin v0.4.1.dev3
```

Inspect the `publish` workflow and test the TestPyPI wheel in a fresh environment.
Install the project's dependencies from PyPI first (for example with
`python -m pip install .` from this checkout), then install the candidate without
resolving dependencies against TestPyPI:

```bash
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps --force-reinstall "bellatrex==0.4.1.dev3"
```

Run the import and rule-output smoke checks from outside the source checkout so
they exercise the installed wheel.

For the stable release, prepare a release PR that changes `__version__` to
`0.4.1`, finalizes the 0.4.1 changelog and repeats the checks. After it merges,
repeat the tag commands above using `v0.4.1`. The workflow runs its release matrix
before publishing. `scripts/release.sh` does **not** edit the version string for
you; commit the correct version through the reviewed PR before using it.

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
