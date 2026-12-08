# Building the webpage
* The webpage is built from `README.md`, `SUMMARY.md`, and `markdown/*.md` into `docs/` with [HonKit](https://github.com/honkit/honkit) (Node.js is required).
  ```bash
  npm install
  npm run build
  ```
* Commit the updated `docs/` to publish it with GitHub Pages.
* Files listed in `.bookignore` (datasets, unpublished chapters, build settings) are not copied to `docs/`.
