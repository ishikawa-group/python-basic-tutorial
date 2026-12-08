# Sphinx configuration (prototype of the Sphinx version of this tutorial)
# Build: sphinx-build -b html . _build/html

project = "Python Introduction"
author = "Ishikawa group"
copyright = "Ishikawa group"

extensions = [
    "myst_parser",         # Markdown (MyST) sources
    "sphinx_copybutton",   # "copy" button on code blocks
]

# The pages are listed in index.md; everything else is ignored
exclude_patterns = [
    "_build", "docs", "node_modules", "gan", "transformer", "data",
    "README.md", "SUMMARY.md", "BUILD.md",
    "**/.venv", ".venv",
]

# MyST (Markdown) settings
myst_enable_extensions = [
    "dollarmath",   # $...$ and $$...$$
    "amsmath",      # \begin{align} etc.
]
myst_heading_anchors = 3   # make anchors for headings (used by the links to the answers)

# HTML output
html_theme = "sphinx_book_theme"
html_title = "Python Introduction"
html_theme_options = {
    "repository_url": "https://github.com/ishikawa-group/python-basic-tutorial",
    "use_repository_button": True,
    "show_navbar_depth": 1,
}
html_static_path = ["_static"]
html_css_files = ["custom.css"]
