# Contributing

Contributions are welcome, whether that is a bug report, a new example, a docs fix
or a change to the sampler.

## Setting up

```bash
git clone https://github.com/zachariahjones05/rinse.git
cd rinse
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install   # runs ruff on every commit
```

## Running the tests

```bash
pytest
```

The first run compiles the sampler for about a minute; after that the suite is
quick.

## Editing the sampler

The README's file table says which module in `src/rinse/` holds what. Two rules
matter when changing the code:

- **Clear numba's cache after editing.** numba caches each compiled function
  next to its source file and does not notice changes in *other* files, so a
  stale cache can run old code. Delete it and let it recompile:

  ```bash
  find src/rinse -name '*.nbi' -delete -o -name '*.nbc' -delete
  ```

- **Keep the bound deterministic.** `build_decomposition` must stay a pure
  function of (live set, f, X, min_size), because the evidence pass rebuilds
  every past decomposition from the recorded history.

To add a run option, add a row to `RUN_OPTIONS` in `sampler.py` and the same
argument to `run_core` in `driver.py` at the same position.

## Editing the documentation

All docs live in `docs/` and are written in Markdown
([MyST](https://myst-parser.readthedocs.io/) flavour, which adds maths and
directives such as notes and warnings).

| To change...                 | Edit                                             |
| ---------------------------- | ------------------------------------------------ |
| A page of the user guide     | `docs/*.md`                                      |
| The sidebar / page order     | the `toctree` blocks in `docs/index.md`          |
| The API reference            | docstrings in `src/rinse/`                       |
| Site settings and theme      | `docs/conf.py`                                   |

Preview your changes with a live-reloading server, which rebuilds as you save:

```bash
sphinx-autobuild docs docs/_build/html
```

then open <http://127.0.0.1:8000>. For a one-off build that fails on any warning
(this is what CI runs):

```bash
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

You can also edit any page directly on GitHub: every page of the hosted docs has
an "Edit this page" link.

## Adding an example

Examples are notebooks in `docs/examples/`. They are executed on every docs build,
so they can never go out of date without CI noticing.

1. Copy `docs/examples/gaussian.md` to a new file, e.g. `docs/examples/rosenbrock.md`.
2. Edit the text and `{code-cell}` blocks.
3. Add the file name (without extension) to the `toctree` in `docs/examples/index.md`.

The `.md` format is plain text, so it diffs cleanly in pull requests. If you prefer
working in Jupyter, either save an `.ipynb` file in the same folder, or install
[jupytext](https://jupytext.readthedocs.io/) (`pip install jupytext`) and open the
`.md` file directly as a notebook in JupyterLab.

## Pull requests

1. Create a branch from `main`.
2. Add tests for new behaviour and update the docs.
3. Make sure `pytest` and the docs build pass locally.
4. Open a pull request. CI runs the tests on several Python versions and
   operating systems, and builds the docs.

## Releasing (maintainers)

The version number comes from git tags. To release:

1. Create a GitHub release with a new tag such as `v0.1.0`.
2. The `Release` workflow builds the package and publishes it to PyPI.
