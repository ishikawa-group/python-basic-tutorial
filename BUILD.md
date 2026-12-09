# Building the webpage
* The webpage is built from `README.md`, `index.md`, and `markdown/*.md` into `docs/` with [Sphinx](https://www.sphinx-doc.org/) (Python is required).
  ```bash
  pip install -r requirements-docs.txt
  sphinx-build -b html -d _build/doctrees . docs
  ```
* Commit the updated `docs/` to publish it with GitHub Pages.
* The settings are in `conf.py`. The Markdown files are read with [MyST-Parser](https://myst-parser.readthedocs.io/), and the theme is [furo](https://pradyunsg.me/furo/).
* The table of contents is in `index.md`. When you add a page, add it there.
* The example scripts (`gan/*.py` and `transformer/*.py`) are also copied to `docs/`; the datasets are not.

# Notes on writing the Markdown files
* Use only one `#` heading (the page title) in a page, and `##`, `###` for the sections.
* Images are written with the `image` directive.
  ````
  ```{image} ../fig/mlp.png
  :width: 60%
  :align: center
  ```
  ````
* Equations with `\begin{align*}` or `\begin{gather*}` are written without `$$`, with blank lines before and after.
* Links to the answers are Markdown links to the headings of `answer.md`, like `[answer](./answer.md#function-1)`.
