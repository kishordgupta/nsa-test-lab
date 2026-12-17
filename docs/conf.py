"""Sphinx configuration. Build with ``sphinx-build -W docs docs/_build/html``."""

import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
sys.path[:0] = [str(DOCS / "_ext"), str(DOCS.parent / "src")]

from nsa_test_lab import __version__  # noqa: E402

project = "nsa-od"
author = "Kishor Datta Gupta"
copyright = "Kishor Datta Gupta"
version = release = __version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "matplotlib.sphinxext.plot_directive",
    "nsa_docs",
]
exclude_patterns = ["_build"]
templates_path = ["_templates"]
# Fail on broken references to this package. Words in type descriptions, such
# as "optional" and "shape", look like references too, so skip the rest.
nitpicky = True
nitpick_ignore_regex = [("py:.*", r"(?!nsa_test_lab).*")]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3

autodoc_member_order = "bysource"
autosummary_generate = True
napoleon_google_docstring = False
napoleon_use_rtype = False
napoleon_custom_sections = ["Fitted attributes"]  # written by nsa_docs

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
}

doctest_global_setup = """
from importlib.util import find_spec
has_pyod = find_spec("pyod") is not None
"""

plot_include_source = False
plot_html_show_source_link = False
plot_html_show_formats = False
plot_formats = [("png", 160)]

html_theme = "furo"
html_title = f"nsa-od {release}"
html_baseurl = "https://kishordgupta.github.io/nsa-test-lab/"
html_theme_options = {
    "source_repository": "https://github.com/kishordgupta/nsa-test-lab/",
    "source_branch": "main",
    "source_directory": "docs/",
}
linkcheck_anchors = False
