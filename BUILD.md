# Building the webpage
* The webpage is built from `README.md`, `SUMMARY.md`, and `markdown/*.md` into `docs/` with [HonKit](https://github.com/honkit/honkit) (Node.js is required).
  ```bash
  npm install
  npm run build
  ```
* Commit the updated `docs/` to publish it with GitHub Pages.
* Files listed in `.bookignore` (datasets, build settings) are not copied to `docs/`.

# Building the webpage with Sphinx (prototype)
* This branch also contains the settings for [Sphinx](https://www.sphinx-doc.org/) with [MyST-Parser](https://myst-parser.readthedocs.io/), which reads the same Markdown files.
  ```bash
  pip install -r requirements-docs.txt
  sphinx-build -b html . _build/html
  ```
* Open `_build/html/index.html` in the web browser to see the result.
* The settings are in `conf.py`, and the table of contents is in `index.md` (it corresponds to `SUMMARY.md` of HonKit).
* The Markdown files on this branch were modified for Sphinx (images, links to the answers, heading levels, and equations), so some parts are not displayed correctly with HonKit.
