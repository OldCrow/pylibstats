# AGENTS.md

This file provides project-scoped guidance to AI agents and contributors working in this repository.

## Project Overview

`pylibstats` provides Python bindings for `libstats` via `nanobind` and `scikit-build-core`.
Layout: `src/pylibstats/` (`_core.cpp`, `_common.h`, `__init__.py`, `.pyi` stubs), `tests/`, `docs/`.

## Architecture

`_core` is a single nanobind extension module built via scikit-build-core.
`CMakeLists.txt` tries `find_package(libstats)` at its declared version
floor first, falling back to `FetchContent` at its `GIT_TAG` (no implicit
sibling-directory preference, unlike pylibhmm — deliberate; see PLAN.md).
An installed libstats therefore wins over the pin. Those two version strings
live only in `CMakeLists.txt`; do not restate them in prose. The weekly
`pin-currency` CI job reads them there (see PLAN.md), so `CMakeLists.txt` is
the single source of truth.

Batch **input** (`pdf`/`log_pdf`/`cdf`) is zero-copy: a `std::span` is built
directly over the NumPy buffer and consumed synchronously within the same
bound call, while the Python call frame keeps the array alive. That
synchronous-consumption contract is what makes it safe; **don't add a batch
binding that stores the span past the call** (silent use-after-free).
`fit()` and batch `ppf` are the two exceptions to the zero-copy input path.

Keep `_core.cpp`, `__init__.py`, and the `.pyi` stubs consistent, and
hand-edit the stubs: no generator exists, so they drift silently.
Full rules: `docs/ARCHITECTURE.md`.

## Session Start

**Requires Python ≥ 3.11.** Follow the standard architecture-check ritual:
[SESSION-START.md](https://github.com/OldCrow/standards/blob/main/SESSION-START.md).

## Build Commands

Run from the repository root; the commands are the same on all platforms:

```bash
python -m pip install -e ".[test]" -Ccmake.build-type=Release
python -m pytest tests -q
```

`pip install -e` (scikit-build-core) is the authoritative build.
`CMakePresets.json` exists only for direct-CMake debugging.

To build against a local `libstats` install, pass
`-Ccmake.define.libstats_DIR=<install>/lib/cmake/libstats` with
`--no-build-isolation`; never override `CMAKE_PREFIX_PATH`, which breaks
nanobind discovery. Full command: README "Building against a local libstats".

## Platform-Specific Notes

The active Python, the extension, and any local `libstats` install must
target the same architecture (`arm64` vs `x86_64` on macOS; compatible
MSVC/x64 settings on Windows); a mismatch fails at import and reads like a
packaging bug. Compiler and OS floors: README "Building from source". Toolchain
setup and generator rules:
[WINDOWS-TOOLCHAIN.md](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md),
[CMAKE-HOUSE-STYLE.md](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md).

## Linting

Run `python -m pre_commit run --all-files` (ruff, whitespace, YAML/JSON
hooks; config in `.pre-commit-config.yaml` and `pyproject.toml`) and
`bash scripts/lint-cpp.sh` (cppcheck on the binding layer). CI enforces both.
Run bare `mypy`, never `mypy src/pylibstats`: `__init__.pyi` shadows
`__init__.py`, so a directory target silently skips the `.py` body. Keep its
`python_version = "3.12"` (numpy's stub does not parse on 3.11; reason in
`pyproject.toml`). README "Contributing" has the rest.

Pyright reads `[tool.pyright]` from the directory its server starts in. The
pyright-lsp plugin starts it in the session's working directory, so a session
opened above this repo type-checks against the system Python: the repo
`.venv` and the editable install are invisible, and `reportMissingModuleSource`
fires on the compiled `_core` import (seen 2026-09-01). That warning is not a
repo defect. Open the session in the repo, or run `pyright src/pylibstats` from
the repo root, which is the authoritative check.

## CI / Validation

Fleet-wide workflow rules (runner budget, bounded parallelism, ISA hazards on
hosted runners, action pinning, wheel builds):
[CI House Style](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md).
Wheel builds follow the fleet wheel contract
([§9](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md#9-wheel-builds-pylibhmm-pylibstats));
the standard is the single copy, so do not restate it here. Workflows are in
`.github/workflows/` (`ci.yml`, `wheels.yml`, `lint-workflows.yml`).

`main` requires verified signatures. No check is required on
`main`: read the PR's CI run, then merge by hand with a merge commit
(`gh pr merge --merge`), which keeps the signed commits; a squash replaces
them. Rebase-merge and auto-merge are disabled. Documentation-only pushes to
`main` start no CI run (`paths-ignore`).

## Reading map — load on demand, not preemptively
- Full architecture detail (build model, `_common.h` zero-copy
  exceptions, `__init__.py` design, type-stub policy, API-change rules) →
  `docs/ARCHITECTURE.md`.
- Compiler/OS floors, local-libstats build, linting detail → `README.md`.
- What each repo document is for, and how they cross-reference →
  [DOC-CONVENTIONS.md](https://github.com/OldCrow/standards/blob/main/DOC-CONVENTIONS.md).
- Session state, decisions, open items → `PLAN.md`.

## Open Items
See PLAN.md for current status, in-progress work, and open questions.
