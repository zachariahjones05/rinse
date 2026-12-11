# Installation

rinse requires Python 3.10 or later, numpy, scipy, and numba 0.59 or later.

## From source

```bash
git clone https://github.com/zachariahjones05/rinse.git
cd rinse
pip install .
```

## For development

Install in editable mode with the test, docs and lint tools:

```bash
pip install -e ".[dev]"
pre-commit install
```

The first run of a sampler compiles it, which takes about a minute; numba caches
the result on disk so later sessions start quickly.

See {doc}`contributing` for how to run the tests and build these docs locally.
