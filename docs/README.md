# Documentation Sources

This document is intended for contributors who build or edit the documentation site.
The site is built with Sphinx, the pydata-sphinx-theme and MyST.
The user pages are written in Markdown.
The Python API reference is generated from the docstrings, with signatures taken from the type stubs (`_ext/stubsig.py`).
`.github/workflows/docs.yml` builds and checks the site.
A release waits for that build, as it waits for CI.
`docs-deploy.yml` publishes the site to GitHub Pages after the release.
Each release is placed in its own directory (`/0.3.1/`, `/0.4.0-pre1/`), which later releases never replace.
The newest final release is also published as `/stable/`.
`docs-dev.yml`, which is started by hand, publishes `/dev/`.

`docs/build.sh` runs the same steps as CI.
It builds and installs the extension, installs `requirements.txt`, checks the API reference, and builds the site with warnings treated as errors.

```sh
docs/build.sh                  # build into docs/_build/html
docs/build.sh --serve          # build, then serve on http://localhost:8000
docs/build.sh --clean --serve  # rebuild every page (every example runs again)
docs/build.sh --skip-install   # use the installed extension and packages as they are
```

The same steps, run by hand:

```sh
cd annoray-python && maturin develop --release && cd ..
pip install -r docs/requirements.txt
python docs/_tools/check_api.py                 # every public name is in docs/api/*.md
sphinx-build -b html -W --keep-going -d docs/_build/doctrees docs docs/_build/html
```

- `api/*.md` holds the reference pages.
  A new public method or function goes into the right section there, and `check_api.py` fails until it does.
- Pages with `file_format: mystnb` front matter (the overview, the user guide and the API reference pages) are executed when the site is built.
  Their output is therefore real, and an example that raises an exception fails the build.
  Each API section opens with an example of its core operations, and a new section requires one as well.
- Versions are never written into the pages by hand.
  The placeholders `@RUST_VERSION@`, `@PYTHON_VERSION@` and `@CRATE_VERSION@` are filled in when the pages are read (see `conf.py`).
  Their values come from `Cargo.toml`, from `annoray-python/pyproject.toml` and from the release being built (`DOCS_VERSION`, or the newest release tag for `dev`).
- `_tools/deploy.py` places a build in a checkout of `gh-pages` and rebuilds the version switcher (`switcher.json`).
