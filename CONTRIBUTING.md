# Contributing to annoray

This document is intended for anyone, human or agent, contributing code, tests or documentation to annoray.
It defines the conventions of the workspace: its layout, the rules that library code follows, the checks a change passes, and the style of its documentation.

## Repository

The workspace holds the Rust crates, the Python package, the test fixtures and the documentation site.

| Path                          | Contents                                                                                                    |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `annoray/`                    | The library: data model, operations, CF encoding and decoding, netCDF, HDF5 and Zarr I/O                    |
| `crates/annoray-units/`       | Units: UDUNITS-2 and CF parsing, exact conversion, CF calendars, dimension-typed quantities                 |
| `crates/annoray-hdf5/`        | The pure-Rust HDF5 reader and writer                                                                        |
| `crates/annoray-zarr/`        | The pure-Rust Zarr v2 and v3 reader and writer                                                              |
| `crates/annoray-codecs/`      | The compression codecs shared by the HDF5 and Zarr crates                                                   |
| `crates/annoray-macros/`      | The `isel!` and `sel!` procedural macros                                                                    |
| `crates/annoray-pyo3/`        | Exchange of annoray values with the Python package from other PyO3 extension modules                        |
| `annoray-python/`             | The Python package: the extension module `annoray._annoray` (`src/`) and the Python modules (`python/`)     |
| `fixtures/`                   | Golden files, and the Python scripts that generate them                                                     |
| `fuzz/`                       | The `cargo-fuzz` targets, a workspace of their own ([fuzz/README.md](fuzz/README.md))                       |
| `docs/`                       | The documentation site ([docs/README.md](docs/README.md))                                                   |
| `ci/`                         | The locked versions of the Python packages that CI installs ([ci/README.md](ci/README.md))                  |
| `tools/`                      | Versioning, publishing, the CI lock, and the generator of the unit table                                    |

- The standalone crates (`annoray-units`, `annoray-hdf5`, `annoray-zarr`, `annoray-codecs`) do not depend on `annoray`.
  A change to one of them keeps it usable on its own.
- The minimum supported Rust version is 1.97, with edition 2024 (`rust-version` in `Cargo.toml`).
- The maintainer reviews, commits and releases changes.

## Library Code

### Code That Cannot Panic

Library code never panics on any input, whether it comes from a user, a file or the network.
Every failure is returned as a `Result`.
The workspace lints in `Cargo.toml` enforce this rule, and `clippy.toml` permits the lints in tests.

- The workspace denies `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `unreachable`, `indexing_slicing` and `unwrap_in_result`.
  It warns on `arithmetic_side_effects` and `missing_errors_doc`.
- The workspace denies `unsafe_code` and warns on `missing_docs`.
- Code outside tests does not index or slice with `[]`.
  It uses `get` and `get_mut`, iterators and checked helpers, and handles the missing value.
- A state that the code holds to be impossible is returned as an error, not raised with `unreachable!`.
- An exception is permitted only where the operation cannot fail, such as indexing in a `const fn`, where an out-of-range index is a build error.
  The exception is an attribute on the smallest item that requires it, with a comment that states why the operation cannot fail.
- Third-party functions that panic are replaced by their non-panicking variants (`from_shape_vec`, `checked_add_signed`, `from_ymd_opt` and others), and shapes are checked before any call that can panic.
- The types in `arithmetic-side-effects-allowed` (`clippy.toml`) are exempt from `arithmetic_side_effects`, because their operators cannot panic.

### Untrusted Input

- Every size, offset and count read from a file passes through `checked_mul`, `checked_add` or `usize::try_from`.
- Buffers are allocated with `try_reserve`, after the requested size has been checked against the length of the file and the read limits.
- A corrupt file gives an error.
  It never gives a panic, an abort or an allocation past the read limits.
- The fuzz targets check this rule.
  An input that once failed is kept in `fixtures/fuzz/`, with a test that opens it (`annoray/tests/read_limits.rs`).

### Errors

- Each crate has its own error enum, derived with `thiserror`.
  The facade's `annoray::Error` wraps them with `#[from]`.
- Error enums are `#[non_exhaustive]`.
  A public API does not return `Box<dyn Error>`.
- An error carries the context that locates the failure in a large file: the variable, the dimension, the file offset or the HDF5 object address.
- Operations that can fail on units or dimensions return `Result`, the arithmetic operators included.

### Departures from xarray

The annoray library follows the API of xarray.
A departure from it is deliberate: unit-aware comparisons, the absence of unchecked casts, and immutable values from Python are examples.
Each departure is listed in [docs/xarray-differences.md](docs/xarray-differences.md), and a test checks it.

## The Python Package

- The extension module is written with PyO3 in `annoray-python/src/`.
  Methods that compose native operations, and the conversions to pandas, are written in Python (`annoray._methods`, `annoray._pandas`) and forwarded from the extension (`src/forward.rs`).
- The type stubs of the extension module, `annoray-python/python/annoray/_annoray.pyi`, are written by hand.
  A new public class, method or function is added to them, because pyright checks the package against them and the documentation takes its signatures from them.
- Python code is formatted and linted with ruff (line length 100) and type-checked with pyright, as configured in `annoray-python/pyproject.toml`.
- Text that the package reads or writes names its encoding.
  The tests run with `PYTHONWARNDEFAULTENCODING=1`, which makes a missing encoding an error.
- The examples are pairs: each script in `annoray-python/examples/` prints exactly what its twin in `annoray/examples/` prints.
  The Python examples run without xarray or pandas.
  A new example is written in both languages and added to `NAMES` in `annoray-python/tests/test_examples.py`.

## Tests

- The Python tests compare annoray with xarray: the same operation gives the same values, coordinates and attributes.
- The golden files in `fixtures/` are written by the scripts `fixtures/gen_*.py`, with xarray, netCDF4 and h5py.
  The files are committed, so that Python is required only to regenerate them.
- Property tests (`proptest`) cover the units library and the file formats.
- The unit tables of `docs/user-guide/units.md` are tested against the units engine (`annoray-python/tests/test_unit_docs.py`).
- `crates/annoray-units/src/table.rs` is generated from the UDUNITS-2 database by `tools/gen_unit_table.py`, and is not edited by hand.
- A test changed to match new behavior is stated as such when the change is reported, with the reason for the new expectation.

## Checks Before a Change Is Reported

CI runs only for a release and when it is started by hand, so every change is checked locally first.
The commands below run the same checks as `.github/workflows/ci.yml`; run those for the crates and the package that the change touches, and all of them for a change that affects several.

```sh
# Format and lints
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings

# Rust tests; --all-features builds netCDF-C and HDF5 from source, which requires cmake
cargo test --workspace --all-features
cargo test -p annoray                                   # without C libraries
cargo test -p annoray --no-default-features --test minimal_features

# The Python package
cd annoray-python && maturin develop --release && cd ..
pip install "./annoray-python[test]" -c ci/constraints.txt
PYTHONWARNDEFAULTENCODING=1 pytest annoray-python/tests
cd annoray-python && ruff check . && ruff format --check . && pyright && cd ..

# The documentation site
docs/build.sh
```

- CI also lints `annoray` with each format feature disabled and with each typed-unit bridge alone; a change to features runs those lines of `ci.yml` too.
- A change to the minimum supported Rust version, or one that uses a newer language feature, is checked with `cargo +1.97 check --workspace --all-targets`.
- The versions of the Python packages that CI installs are locked in `ci/constraints.txt`.
  They are changed only with `tools/lock_ci.py`, as [ci/README.md](ci/README.md) describes.

## Documentation

- The Rust API is documented in doc comments, and the Python API in docstrings and the stubs.
  Every public item has documentation, and every fallible public function documents its errors.
- A new public Python name goes into the right section of `docs/api/*.md`.
  `docs/_tools/check_api.py` fails until it does.
- The pages of the user guide and of the API reference are executed when the site is built, so their output is real and an example that raises fails the build.
- Versions are never written into the pages by hand: the placeholders `@RUST_VERSION@`, `@PYTHON_VERSION@` and `@CRATE_VERSION@` are filled in when the site is built.

## Releases

- A release is a tag `vX.Y.Z`, or `vX.Y.Z-preN` for a pre-release.
  The version of every crate and of the Python package is derived from the tags by `tools/version.py`.
- Pre-releases stop at `pre9`, because Cargo compares `pre10` as text and sorts it before `pre9`.
- Pushing a tag runs `.github/workflows/release.yml`.
  It publishes nothing until CI, the documentation build, every wheel and its tests, and the source distribution have passed.
  It then publishes the crates to crates.io (`tools/publish_crates.py`), the package to PyPI, a GitHub release, and the documentation of the release.

## Documentation Style

These rules apply to every document in the repository, to doc comments and docstrings, and to the messages of errors.
Apply every rule to the whole document being edited, not only to the sentence that prompted it.

### Register

- Write in a formal technical register.
  State what the software is, requires and does; do not address the reader conversationally.
- Use the standard terms of the field: those of xarray, NumPy, netCDF, HDF5, Zarr and the CF conventions.
  Do not invent terms where a standard one exists.
- Prefer precise verbs: "requires", "supports", "permits" and "is rejected", over "needs", "can", "gets" and "is refused".
  A literal message, field or API name keeps its spelling.
- Write "enables" and "disables", not "turns on" and "turns off".
- Do not use colloquial, whimsical or elliptical phrasing, contractions, or asides in parentheses that add no information.
- Write complete sentences with their articles.
- Do not list negatives as "no X, no Y".
  Use "without X or Y", or state what is used instead.

### Precision

- Name every component and value exactly, with the names the code uses.
  Use one name per concept throughout all documents.
- Name a value by what it means, not by its position in a list.
- Add the qualifier that removes ambiguity: "the fill value of the variable", not "the value".
- Define a key term with its abbreviation at first use, then use the abbreviation.
- Write each quantity with its unit, in the unit's standard symbol: µm, not um; MiB, not MB, for binary sizes.
- Pronouns must have one clear referent; repeat the noun if in doubt.

### Content

- **State the audience** in the first sentence of each document.
- **Verify every claim against the code** before writing it.
  Never leave placeholders in committed text.
- **References state what the code does.**
  They do not record the history of a decision.
- **Do not record status that changes over time** in a reference, such as "not yet", "for now" or "currently".
  State the lasting rule instead.
- **State limits and their consequences** with the feature: what it supports, what it rejects, and what a reader must do instead.
- **State rules completely and generally**: name every case a rule covers.
- **Link external concepts to their authoritative source** at first mention: a specification, a standard or a paper.

### Summaries

The first line of every doc comment and docstring is its summary, which stands alone and ends with a period.

- The summary of a function or method is in the imperative mood: "Return the unit of the data.", not "Returns the unit of the data.".
  This applies in Rust and in Python alike, as [PEP 257](https://peps.python.org/pep-0257/) states for Python.
- The summary of a getter or property is a noun phrase, because Python reads it as an attribute: "The unit of the data.", or "Whether the values are still on disk." for a boolean.
- The summary of a type, field, constant or module is a noun phrase: "A unit of measurement, parsed and checked when made."

### Sentences and Lines

- **One sentence per line** (semantic line breaks) in Markdown.
  Never wrap a sentence across lines at a fixed column, and never place two sentences on one line.
  This keeps diffs limited to the sentence that changed.
- Doc comments and docstrings stay within the line length of their language (100 columns), and place each sentence on a new line where it fits.
- **One statement per sentence.**
  Split compound sentences rather than chaining clauses with "and … and".
- **No line starts with a lowercase word**, such as the name annoray.
  Reword the sentence so that it begins with a capital.
  A line may start with a code span, such as a command in backticks.
  This includes list items: an item after a lead-in sentence starts with a capital.
  In a doc comment, a sentence that continues past the line length continues on the next line in lowercase where its words require.
  Names whose standard spelling is lowercase keep it where they stand alone: a heading that consists of the package name (`# annoray`), and table cells that hold unit names (SI writes them in lowercase) or operation names.
- An error message starts with a lowercase word and ends without a period, as is conventional in Rust and Python.
  It names the value at fault, such as the dimension, the variable or the unit.
- Do not run a formatter over Markdown documents, because formatters join and rewrap lines.
- Inside list items, continuation sentences are indented to the item's text.
- Check grammar, including subject-verb agreement and punctuation.

### Formatting

- Headings use Title Case: "Code That Cannot Panic", "Untrusted Input".
- Callouts use GitHub's syntax, with every line quoted:

  ```markdown
  > [!NOTE]
  > A lazy variable is read when its values are first required.
  ```

- Introduce a checklist or table with a sentence when its purpose is not obvious from the heading.
- Use tables for reference material (options, encodings, error variants) and numbered lists for procedures.
- Tables keep one row per line, with aligned columns.
  Prose in table cells follows the same rules as prose elsewhere.
- Command examples go in fenced code blocks, with short comments.
