# CI's Python Packages

This document is intended for maintainers who update the Python packages that continuous integration (CI) installs.
Every package that CI installs from PyPI is locked to an exact version in `constraints.txt`, so a new release of a dependency never changes a CI run on its own.
The workflows install what each job requires with `pip install ... -c ci/constraints.txt`.
Each job still installs only its own packages, at the locked versions.

- `constraints.in` names what CI installs: the `test` extra of annoray, `docs/requirements.txt`, and the tools and references that CI adds beside them.
  The version ranges stay in `annoray-python/pyproject.toml` and `docs/requirements.txt`, so an installation of `annoray[test]` outside CI is not pinned.
- `constraints.txt` is generated from `constraints.in` by `python tools/lock_ci.py`, which requires `uv`.
  The resolution is universal: it is valid on every Python from 3.11 and on Linux, macOS and Windows.
  It uses markers where a package requires different versions, because NumPy, SciPy and zarr have dropped Python 3.11.

To move to newer versions, run the following commands:

```sh
pip install uv
python tools/lock_ci.py --upgrade
```

Then run the test suite against the new pins, locally and in CI, before committing them.
The maturin that builds the wheels of a release (`maturin-version` in `.github/workflows/release.yml`) is kept equal to the `maturin` pin by hand.

Every package of every job has binary wheels at the locked versions, except `bottleneck` on Intel macOS, for which no final release publishes wheels.
There, pip builds `bottleneck` from source.
