# How This Repo's Python Environment Is Compiled and Provided

This document describes the build pipeline that turns `requirements.bak.txt` into a
fully locked, reproducible Python environment using Nix + uv2nix — the pipeline
`nixpython.md` from commit `2260206` describes, made real for Scream P100 (P1 `0435de3`,
P2 `9cd7ea1`). Every Python environment this flake provides is the deterministic one:
the dev shell's `python3`, the protocol test's interpreter, and `.#pythonEnv`.

The build produces:

1. A namespaced Python environment at `result/bin/scream-env/` (`nix build .#pythonEnv`)
2. A dev shell (`nix develop`) whose `python3` is that locked environment
3. `nix flake check`'s protocol test running on the same locked interpreter

No HTML report and no launcher binary: this repo has no report to open — that part of
the original document does not apply here (see "Deviations" below).

## Key Files

| File | Purpose |
|------|---------|
| `flake.nix` | Project entry point; dev shell wires the locked env in |
| `nix/package.nix` | The uv2nix block, the `pythonEnv` derivation, the protocol test |
| `nix/requirements.bak.txt` | **Editable source** for the dependencies |
| `nix/requirements.txt` | Generated: resolved dependencies from `uv pip compile` |
| `nix/pyproject.toml` | Generated: TOML metadata for uv2nix (name `scream`) |
| `nix/uv.lock` | Generated: fully pinned dependency versions + wheel hashes |
| `nix/update-lock.sh` | Script to regenerate the lock files from `requirements.bak.txt` |
| `nix/myCustomOverrides.nix` | Hook for forcing nixpkgs-built packages (torch, etc.) |

## The Build Pipeline

### Step 1: Dependency Resolution (`./nix/update-lock.sh`)

The pipeline starts with `nix/requirements.bak.txt`, which the user edits. For this
repo the third-party set is exactly two packages — the tree's only non-stdlib imports:

- `numpy==2.5.3` — the table tools (`nix/q4e_test/table_identity.py`,
  `scripts/mtp_q4.py`, `engine/tools/cpu_experts_real.py`, `engine-q35/d2_ref.py`,
  the engine-inkling2 tools)
- `jinja2==3.1.6` — `engine-q35/serve_qwen4.py`'s chat-template machinery,
  `engine-inkling2/tools/template_check.py`

(`markupsafe==3.0.3` is jinja2's dependency, pinned too so the lock is honest about
what it pulled in. Everything else Python in the tree — `test_protocol.py`,
`gen_iq2_tables.py`, the unittest suites — is stdlib-only.)

`update-lock.sh` performs the doc's three operations:

1. **`uv pip compile`**: resolves `requirements.bak.txt` to a fully pinned
   `requirements.txt`
   ```bash
   uv pip compile requirements.bak.txt -o requirements.txt --upgrade --prerelease=allow
   ```

2. **`gen_toml`**: writes `pyproject.toml` — `name = "scream"`, `version = "0.1.0"`,
   `requires-python = ">=3.12"`, the dependency list extracted from
   `requirements.txt`. No `[tool.uv.sources]` entries: every dependency is a plain
   PyPI wheel (the original doc's torch-CPU-index example does not apply here).

3. **`uv lock`**: generates `uv.lock` with hashes and exact versions for every
   dependency.

This step needs network access to PyPI. The generated files are committed (gotcha
#4 below) — the committed lock, not a re-resolution, is what `nix build` consumes.

### Step 2: Nix Evaluation (`flake.nix` -> `nix/package.nix`)

`nix/package.nix` carries the uv2nix block; `flake.nix` exposes it as `.#pythonEnv`
and puts the locked venv on the dev shell's PATH (replacing nixpkgs' moving
`python3`). The engines (`.#q4e`, `.#engine`) are untouched by any of this.

### Step 3: uv2nix Integration (`nix/package.nix`)

The doc's three pinned Git repositories, with the doc's exact revs (hashes included —
`pkgs.fetchgit` with rev+sha256 is hermetic and pure-eval-safe, gotcha #1):

```nix
pyproject-nix          = rev "ddc400a6883b042646d0940e65971bb7f7e96107"  # pyproject.nix
uv2nix                 = rev "a541fda20d6784d88789cfcb221638b7c25a23dd"
pyproject-build-systems = rev "953d35d03a51dbecaf3feb3fb679eb63e90ebeb4"
```

#### Loading the Workspace

```nix
workspace = uv2nix.lib.workspace.loadWorkspace {
  workspaceRoot = ./.;
};
```

`package.nix` lives in `nix/`, so this reads `nix/pyproject.toml` and `nix/uv.lock` —
exactly the two files step 1 generates.

#### Creating the Overlay

```nix
uvLockedOverlay = workspace.mkPyprojectOverlay {
  sourcePreference = "wheel";  # prefer wheels over source builds
};
```

Everything in the lock has a cp312 wheel (numpy 2.5.3's
`cp312-cp312-manylinux_2_28_x86_64`, markupsafe's cp312 manylinux, jinja2's
`py3-none-any`), so nothing here ever falls back to an sdist build.

#### Constructing the Python Package Set

The doc's overlay order, composed with `lib.composeManyExtensions`:

1. **build-systems**: provides build dependencies (none needed here — no sdist builds)
2. **uvLockedOverlay**: adds all packages from `uv.lock`
3. **myCustomOverrides**: forces nixpkgs-built packages on top (the hook file, empty)

#### Building the Virtual Environment

```nix
appPythonEnv = pythonSet.mkVirtualEnv "scream-env" workspace.deps.default;
```

A complete virtualenv with all locked dependencies — `bin/python3` (3.12),
`bin/f2py`, `bin/numpy-config`, the activate scripts — structured like a real venv.

### Step 4: The `pythonEnv` Derivation (`nix/package.nix`)

`nix build .#pythonEnv` produces the doc's artifact layout, namespaced so it never
collides with a system `python3`:

```nix
pythonEnv = pkgs.stdenv.mkDerivation {
  pname = "scream-python-env";
  src = pkgs.emptyDirectory;          # only relinks appPythonEnv: unrelated tree
                                      # changes never rebuild it
  nativeBuildInputs = [ appPythonEnv ];
  installPhase = ''
    # the build checks the env works before linking it
    ${appPythonEnv}/bin/python3 -c 'import numpy, jinja2, markupsafe; ...'
    mkdir -p $out/bin/scream-env
    for f in ${appPythonEnv}/bin/*; do ln -s "$f" "$out/bin/scream-env/"; done
  '';
};
```

`passthru.appPythonEnv` carries the raw venv for the dev shell and the protocol
test — `nix flake check` runs `test_protocol.py` on the locked interpreter.

## Output Artifacts

```
result/                        (nix build .#pythonEnv)
└── bin/
    └── scream-env/            # the namespaced locked venv
        ├── python3            # 3.12, numpy 2.5.3 / jinja2 3.1.6 importable
        ├── f2py, numpy-config
        └── activate*
```

`nix develop` puts the same venv's `bin/` on PATH: `python3` there **is** the locked
interpreter (the shellHook echoes which one).

## Custom Overrides

`nix/myCustomOverrides.nix` is the doc's hook: force a package to come from nixpkgs
instead of uv2nix (torch, pyside6/shiboken6 — examples commented in the file). Any
override must be a `python312Packages.*` attribute or it drags a source build in.

## Python Version Constraint

The project uses **Python 3.12** (`pkgs.python312`), per the original document:
numpy's wheels are the reason — the locked `numpy==2.5.3` ships the cp312 manylinux
wheel the env fetches, and 3.12 is what the lock's `requires-python = ">=3.12"`
resolves against. (The original doc's `numpy==1.26.4` example predates this repo's
lock; the constraint it describes — pin the interpreter to the wheel set — is why
`python312` stays.)

## Deviations from the Original Document (commit `2260206`)

| Original | Here | Why |
|----------|------|-----|
| `projectName = "someProject"` | `"scream"` | the doc's placeholder name; must match `pyproject.toml`'s `[project] name` (gotcha #2) |
| p2j -> notebook -> executed HTML report, `xdg-open` launcher | none | this repo has no report; the env is the artifact |
| `numpy==1.26.4`, torch CPU index | `numpy==2.5.3`, no custom sources | the repo's actual dependency set (P1) |
| `builtins.fetchGit` (rev only) | `pkgs.fetchgit` (rev + sha256) | hermetic fetches; the revs are the doc's |
| `nix/Lock2LocalPkgs.sh` in the commands table | not present | that script lived in `2260206`'s tree only; this flake's `flake.lock` is committed as-is |
| doc's flake snippet (`packages.default = pkg`) | this repo's flake filters builder attrs, exposes `.#pythonEnv` | the engines stay `.#default`/`.#q4e`/`.#engine` |

## Gotchas

1. **Pinned git revs**: `fetchGit` without a `rev` fails in pure mode; bump revs
   deliberately (and their hashes with them).
2. **projectName must match**: `package.nix`'s `projectName = "scream"` must match
   `pyproject.toml`'s `[project] name`.
3. **Namespaced venv**: lives at `scream-env/` to avoid collision with system `python3`.
4. **Editable source**: only `requirements.bak.txt` should be edited; run
   `./nix/update-lock.sh` and commit all three generated files.

## Commands Reference

| Command | Effect |
|---------|--------|
| `nix build .#pythonEnv` | Build the locked env (needs network for wheel fetches on first run) |
| `nix develop` | Dev shell: locked `python3` + the engine toolchains |
| `./nix/update-lock.sh` | Regenerate the lock files from `requirements.bak.txt` |
| `result/bin/scream-env/python3 <script>` | Run a script in the locked venv |
| `nix flake check` | Protocol test + header check — the protocol test runs on the locked python |

## Verified (18 Dec 2026, P2 `9cd7ea1`)

- `nix build .#pythonEnv`: 37 s, wheel fetches only, no compilation; the
  derivation's own import check passed.
- **Determinism**: all five env store paths deleted (numpy/jinja2/markupsafe wheels,
  `scream-env`, `scream-python-env`), rebuilt from scratch — identical path
  `/nix/store/0hqgws1nsbri3kh59yzqg8nr4kibh3x2-scream-python-env-0.1.0`.
- The locked env runs: Python 3.12.16, numpy 2.5.3, jinja2 3.1.6, markupsafe 3.0.3.
- `gen_iq2_tables.py` on the locked python reproduces the committed
  `engine-q4e/src/q4e_iq2.cuh` byte-for-byte; `table_identity.py --rows 4` on it:
  "VERDICT: IDENTICAL WEIGHTS" (pearson r 0.997167).
- `nix flake check`: all checks passed (8.9 s).
- `nix develop`: `python3` is the locked `scream-env/bin/python3`, 3.12.16.