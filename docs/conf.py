"""Sphinx configuration for the rinse documentation."""

import rinse

# -- Project information -----------------------------------------------------
project = "rinse"
author = "Zachariah Jones"
copyright = f"%Y, {author}"
version = release = rinse.__version__

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",  # pull docstrings into the API reference
    "sphinx.ext.autosummary",  # generate one page per object
    "sphinx.ext.napoleon",  # NumPy-style docstrings
    "sphinx.ext.intersphinx",  # link to Python/numpy docs
    "sphinx.ext.mathjax",  # LaTeX maths
    "sphinx.ext.viewcode",  # [source] links
    "myst_nb",  # Markdown pages + notebooks (.md and .ipynb)
    "sphinx_copybutton",  # copy button on code blocks
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}
exclude_patterns = ["_build", "jupyter_execute", "**.ipynb_checkpoints"]

autosummary_generate = True
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_typehints = "description"
napoleon_google_docstring = False
napoleon_numpy_docstring = True
# make_sampler's "Options" section lists the run options like parameters
napoleon_custom_sections = [("Options", "params_style")]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

# -- MyST / notebooks --------------------------------------------------------
myst_enable_extensions = [
    "amsmath",  # \begin{align} ... \end{align}
    "dollarmath",  # $inline$ and $$display$$ maths
    "colon_fence",  # ::: admonitions
    "deflist",
]
# Notebooks are executed at build time so outputs are never stale.
# "cache" re-runs a notebook only when its code changes.
nb_execution_mode = "cache"
nb_execution_timeout = 600
nb_execution_raise_on_error = True

# -- HTML output -------------------------------------------------------------
html_theme = "furo"
html_title = f"rinse {version}"
html_static_path = ["_static"]
html_logo = "../logo.svg"  # sidebar logo (transparent, works in light and dark mode)
html_favicon = "_static/favicon.png"  # browser-tab icon: the text-only wordmark, squared
html_theme_options = {
    "sidebar_hide_name": True,  # the logo already spells out "rinse"
    "source_repository": "https://github.com/zachariahjones05/rinse",
    "source_branch": "main",
    "source_directory": "docs/",
}
