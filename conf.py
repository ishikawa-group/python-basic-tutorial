# Sphinx configuration of the webpage
# Build: sphinx-build -b html -d _build/doctrees . docs   (see BUILD.md)

import shutil
from pathlib import Path

from docutils import nodes

project = "Python Introduction"
author = "Ishikawa group"
copyright = "Ishikawa group"

extensions = [
    "myst_parser",             # Markdown (MyST) sources
    "sphinx_copybutton",       # "copy" button on code blocks
    "sphinx.ext.githubpages",  # .nojekyll file, needed by GitHub Pages
]

# The pages are listed in index.md; everything else is ignored
exclude_patterns = [
    "_build", "docs", "gan", "transformer", "data",
    "README.md", "BUILD.md",
    "**/.venv", ".venv",
]

# MyST (Markdown) settings
myst_enable_extensions = [
    "dollarmath",   # $...$ and $$...$$
    "amsmath",      # \begin{align} etc.
    "linkify",      # URLs written as they are (https://...) become links
]
myst_linkify_fuzzy_links = False   # only URLs starting with http(s)://, not names like test.py
myst_heading_anchors = 3   # make anchors for headings (used by the links to the answers)

# Code blocks without a language (outputs, diagrams) are not highlighted
highlight_language = "text"

# HTML output
html_theme = "furo"
html_title = "Python Introduction"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_copy_source = False       # do not copy the Markdown sources to the webpage
html_show_sourcelink = False
html_use_index = False         # no index page
html_theme_options = {
    # Link to the repository at the bottom of each page
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/ishikawa-group/python-basic-tutorial",
            "html": """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">
                    <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
                </svg>
            """,
            "class": "",
        },
    ],
}


def copy_scripts(app, exception):
    """Copy the example scripts to the webpage (gan/*.py and transformer/*.py)."""
    if exception is not None or app.builder.format != "html":
        return
    for name in ["gan", "transformer"]:
        outdir = Path(app.outdir) / name
        outdir.mkdir(exist_ok=True)
        for script in sorted((Path(app.srcdir) / name).glob("*.py")):
            shutil.copy(script, outdir)


def strip_blank_lines(app, doctree):
    """Remove the blank lines at the end of each code block (left by literalinclude etc.)."""
    for node in doctree.findall(nodes.literal_block):
        text = node.astext().rstrip()
        if text != node.astext():
            node.rawsource = text
            node[:] = [nodes.Text(text)]


def setup(app):
    app.connect("doctree-read", strip_blank_lines)
    app.connect("build-finished", copy_scripts)
