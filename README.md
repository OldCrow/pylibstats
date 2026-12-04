# pylibstats

Python bindings for [libstats](https://github.com/OldCrow/libstats) — a C++20 statistical distributions library with SIMD batch operations.

## Features

- **27 distributions**: Gaussian, Exponential, Uniform, Poisson, Discrete Uniform, Gamma, Chi-Squared, Log-Normal, Student's t, Beta, Weibull, Rayleigh, Pareto, Von Mises, Binomial, Negative Binomial, Geometric, Laplace, Cauchy, Logistic, Gumbel, Bernoulli, Erlang, Fisher F, Inverse Gamma, Half-Normal, Truncated Normal
- **NumPy integration**: pass arrays directly to `pdf()`, `cdf()`, `log_pdf()` — the SIMD/parallel batch path runs automatically
- **GIL-releasing**: batch operations release the Python GIL for concurrent workloads
- **SciPy-compatible naming**: `pdf`, `cdf`, `ppf`, `fit`, `sample`
- **Input validation**: all constructor, setter, and `fit()` parameters are validated in Python with clear `ValueError` messages

## Quick start

```python
import numpy as np
import pylibstats

dist = pylibstats.Gaussian(mu=0.0, sigma=1.0)

# Scalar
dist.pdf(1.0)
dist.cdf(0.0)        # 0.5
dist.ppf(0.975)      # ~1.96

# Batch (SIMD-accelerated)
x = np.linspace(-4, 4, 100_000)
densities = dist.pdf(x)

# Sampling
samples = dist.sample(n=10_000, seed=42)

# Fitting
dist.fit(samples)
```

## Building from source

Requires Python ≥3.11, CMake ≥3.25, and a C++20 compiler.

Platform floors:

- macOS: 13 Ventura (AppleClang 15 / Xcode 15). Catalina (10.15) is not
  supported from pylibstats v0.3.0 / libstats v2.0.0 onwards.
- Linux: GCC ≥ 13 or Clang ≥ 17. If libstats is not found locally, CMake
  fetches it at the pinned `GIT_TAG` (see `CMakeLists.txt`).
- Windows (MSVC): the Visual Studio CMake generator locates its own
  toolchain, so no per-session `vcvars` activation; non-VS generators and
  direct `cl.exe` use still need it. Do not pin a generator locally. See
  [WINDOWS-TOOLCHAIN.md](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md)
  for setup, the Smart App Control note, and the CMake version requirement.
  A local libstats install must be built with compatible MSVC/x64 settings.
- macOS and local libstats: build libstats for the same architecture
  (`arm64` vs `x86_64`) as the active Python.

```bash
pip install .
```

This fetches libstats via CMake FetchContent if not already installed, at the
version pinned in `CMakeLists.txt` (`find_package` floor and `GIT_TAG`).

### Building against a local libstats

To link against a locally built libstats (e.g. a development branch), install
libstats to a prefix and point `pip` at it:

```bash
# In the libstats repo
cmake --install build --prefix /path/to/libstats/install

# In this repo — use libstats_DIR, not CMAKE_PREFIX_PATH
# (overriding CMAKE_PREFIX_PATH breaks nanobind discovery)
pip install --no-build-isolation -ve . \
    -Ccmake.define.libstats_DIR=/path/to/libstats/install/lib/cmake/libstats
```

`--no-build-isolation` requires build deps in the active environment:

```bash
pip install "scikit-build-core>=0.10,<1.1" "nanobind>=2.0"
```

## Running tests

```bash
pip install ".[test]"
pytest
```

## Examples

See the `examples/` directory:

- `basic_usage.py` — scalar/batch operations, sampling, and fitting
- `benchmark.py` — wall-clock comparison against SciPy (PDF and CDF)
- `scipy_comparison.py` — numerical accuracy verification across all 9 distributions

## Known limitations

- **Beta CDF performance**: the regularised incomplete beta function in libstats is slower than SciPy's implementation (~0.5× speedup). All other distribution/operation combinations are faster.

## Contributing

### Linting

`CMakePresets.json` (schema 6, min CMake 3.25) exists only for direct-CMake
debugging: `release` → `build/`, `debug` → `build-debug/`; no project extras,
no `generator` field. `pip install -e` is the authoritative build. Unlike
pylibhmm, the build prefers an installed `find_package(libstats)` over a
sibling checkout (deliberate; see PLAN.md) and falls back to the pinned
`FetchContent` tag.

**Pre-commit** (`.pre-commit-config.yaml`): enable locally with
`python -m pip install pre-commit`, then `python -m pre_commit install`. The
`precommit` CI job runs the same config on all files and is the gate; the
local hook is opt-in per clone.

**Python** (`src/pylibstats`, `tests/`, `examples/`, `.pyi` stubs included):
ruff via pre-commit, config in `pyproject.toml`; its only version pin is the
hook `rev`. Unlike pylibhmm, `B` (flake8-bugbear) is clean here and fully
enabled, no deferral needed.

**Type checking**: pyright runs via the editor/agent language server only,
not CI (`[tool.pyright]` points it at `.venv`); `pyright src/pylibstats`
reports 0 errors. mypy (issue #6, 2026-09-19) runs in CI (`lint` job; config
in `[tool.mypy]`) and targets `src/pylibstats/__init__.py` explicitly:
`__init__.pyi` shadows `__init__.py` for any directory/package invocation,
so only naming the `.py` file checks the runtime module. `python_version =
"3.12"`, not the 3.11 floor: numpy's bundled stub uses unconditional PEP 695
syntax that mypy will not parse below 3.12 (reproduction in PLAN.md Decided).
Not full `strict`. Run it as bare `mypy`.

**C++ binding layer**: `scripts/lint-cpp.sh` is its own cppcheck invocation,
not a copy of libstats' CI cppcheck, because (a) `_common.h` is a header and
needs `--language=c++` or cppcheck misparses it as C, and (b) libstats' own
cppcheck is informational only (`--error-exitcode=0`); this script enforces
(`--error-exitcode=1`) since it is new tooling for this repo. It needs a
local `../libstats` checkout or `LIBSTATS_INCLUDE`.

**CI**: `ci.yml` runs `build-and-test` over an explicit include-list (all
three Python versions on Linux, oldest and newest only on macOS and
Windows: the version axis rarely diverges by OS for a nanobind extension and
those runners cost 10x/2x Linux minutes), a combined ASan+UBSan job on
Linux, `precommit`, and `lint` (mypy, `scripts/lint-cpp.sh` with libstats
headers cloned at the `GIT_TAG` parsed from `CMakeLists.txt`). `wheels.yml`
(cibuildwheel, pinned) runs on `v*` tags and `workflow_dispatch` only, never
on PRs; it follows the fleet wheel contract
([CI House Style §9](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md#9-wheel-builds-pylibhmm-pylibstats)),
settled here at v0.5.0 (§9 carries the rules and the incidents, this repo's
`CIBW_SKIP` failure at the v0.5.0 tag run included). `lint-workflows.yml`
runs actionlint and zizmor (`--min-severity medium`) on workflow-file changes
only. The weekly canary also runs `pin-currency`, which compares the
`find_package(libstats ...)` floor and `GIT_TAG` in `CMakeLists.txt` against
libstats' newest release: every run answers whether it builds, only the
canary answers whether the pin is current.

### macOS ABI note

From v2.0.0, libstats only supports the system AppleClang toolchain on macOS — the alternate Homebrew LLVM path was removed. Both libstats and pylibstats are therefore always compiled with the same `libc++`, so the v1.x ABI incompatibility (mismatched exception-handling ABIs causing segfaults) no longer applies.

Pylibstats still validates all parameters in pure Python (in `__init__.py`) before calling into the C++ layer. This is retained as good practice and to produce cleaner Python error messages, but it is no longer a safety requirement.

## License

MIT
