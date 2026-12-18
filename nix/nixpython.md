# The Python environment: one locked set of packages, built the same way every time

This repo's Python tooling needs two third-party packages: numpy for the table tools
(`nix/q4e_test/table_identity.py`, `scripts/mtp_q4.py`, the reference and bench
scripts) and jinja2 for `engine-q35/serve_qwen4.py`'s chat-template machinery and
`engine-inkling2/tools/template_check.py`. Everything else Python in the tree is
stdlib: the protocol test, the table generator, the unittest suites.

Before 18 Dec 2026 the ways to get those packages were hand-made and drifting: a
pip venv in /tmp, nixpkgs' moving `python3`. This file describes what replaced them,
a uv2nix pipeline that commit `2260206`'s `nixpython.md` sketched in the abstract
("someProject") and that P1 through P4 built here for real (`0435de3`, `9cd7ea1`,
`4ce419b`, `457769a`). The rule it implements:

> Every Python environment this flake provides is the same environment: the same
> packages, the same interpreter, from the same bytes, on any machine, on any day.

Three surfaces obey it: `nix build .#pythonEnv` (the artifact), `nix develop`'s
`python3` (the dev shell), and `nix flake check`'s protocol test (its interpreter).
All three run the one virtualenv `nix/package.nix` builds from the committed lock.
The engines (`.#q4e`, `.#engine`) are untouched by any of this.

## The chain of files

One editable file feeds everything; everything downstream is generated and committed.

```
nix/requirements.bak.txt      <- the only file a person edits
        |  ./nix/update-lock.sh   (uv pip compile -> gen_toml -> uv lock; needs PyPI)
        v
nix/requirements.txt          generated, intermediate (the resolved pins)
nix/pyproject.toml            generated: name "scream", requires-python ">=3.12",
                              the dependency list uv2nix reads
nix/uv.lock                   generated: every version pinned, every wheel hashed
        |  committed to git: the lock is an *input* to nix build, not a lookup
        v
nix/package.nix               the uv2nix block: pinned pyproject-nix revs,
                              workspace over nix/, wheel-preference overlay,
                              mkVirtualEnv "scream-env"
        v
.#pythonEnv                   result/bin/scream-env/: the namespaced venv
nix develop                   its bin/ on PATH: python3 *is* the locked interpreter
nix flake check               the protocol test runs on it too
```

### The source: `requirements.bak.txt`

Three pins, because the tree's non-stdlib imports are exactly two packages (plus
jinja2's dependency, named so the lock is honest about what it pulled in):

```
numpy==2.5.3
jinja2==3.1.6
markupsafe==3.0.3
```

The `==` pins are what make `update-lock.sh`'s `--upgrade` safe to run any day: it
refreshes the resolution, never the pinned versions.

### The generator: `update-lock.sh`

The doc's three operations, verbatim in spirit: `uv pip compile` (with the doc's
`--upgrade --prerelease=allow`), a `pyproject.toml` written from the resolved
requirements, then `uv lock`. No dev-dependencies, no custom indexes: the repo's
tests are stdlib unittest and every dependency is a plain PyPI wheel. uv is the
NixOS system package; PyPI reachability is the only external need.

### The lock: `uv.lock` (committed)

Four packages: jinja2 3.1.6, markupsafe 3.0.3, numpy 2.5.3, the `scream` project
itself. `requires-python = ">=3.12"`. numpy 2.5.3 carries the
`cp312-cp312-manylinux_2_28_x86_64` wheel; markupsafe its cp312 manylinux wheel;
jinja2 is `py3-none-any`. This is why the build compiles nothing, as noted below.

### The nix side: `nix/package.nix`

The pyproject-nix ecosystem at the doc's exact three revs, each with a hash
(`pkgs.fetchgit`, rev plus sha256: pure-eval-safe and hermetic; the doc's gotcha
about unpinned `fetchGit` is satisfied by construction):

| repo | rev |
|------|-----|
| pyproject.nix | `ddc400a6883b042646d0940e65971bb7f7e96107` |
| uv2nix | `a541fda20d6784d88789cfcb221638b7c25a23dd` |
| build-system-pkgs | `953d35d03a51dbecaf3feb3fb679eb63e90ebeb4` |

Then, in the doc's order:

- `python = pkgs.python312`: the interpreter the wheel set is chosen for. numpy's
  cp312 wheel is the reason 3.12 stays pinned (the original doc's `numpy==1.26.4`
  example predates this lock; the constraint it describes, pin the interpreter to
  the wheel set, is what carries over).
- `loadWorkspace { workspaceRoot = ./. }`: `package.nix` lives in `nix/`, so this
  reads `nix/pyproject.toml` plus `nix/uv.lock`, the two files the generator writes.
- `mkPyprojectOverlay { sourcePreference = "wheel" }`: fetch the locked wheels;
  fall back to an sdist only where none exists. Everything locked has one, so no
  Python here is ever compiled.
- `myCustomOverrides.nix` composed last, so it wins: the hook for forcing a
  nixpkgs build (torch-style cases). Empty today; any future override must be a
  `python312Packages.*` attribute or it drags a source build in.
- `appPythonEnv = pythonSet.mkVirtualEnv "scream-env" workspace.deps.default`:
  the virtualenv itself, with `bin/python3` (3.12), `f2py`, `numpy-config` and the
  activate scripts. A real venv layout, not a patched interpreter.

### The artifact: `.#pythonEnv`

The doc's namespaced-venv design, for the reason it gives there: `result/bin/
scream-env/` never collides with a system `python3`. Two choices worth naming:

- `src = pkgs.emptyDirectory`: the derivation only relinks `appPythonEnv`'s bin/,
  so its hash depends on the locked env alone. An unrelated edit anywhere in the
  tree never rebuilds it.
- The install phase imports numpy, jinja2 and markupsafe under the locked
  interpreter *before* linking anything, so the env is proven to work at build
  time, not at first use.

No launcher and no HTML report: the original document's `someProject` produced an
executed notebook report opened via `xdg-open`; this repo has no report to open.
The env is the artifact. (Recorded in the provenance note below.)

## Changing the dependency set

1. Edit `nix/requirements.bak.txt` (add, remove, or repin).
2. `./nix/update-lock.sh`: regenerates the three generated files (needs PyPI).
3. Commit all of them. The committed lock is what makes the next `nix build`
   deterministic; an uncommitted lock means the next build resolves differently
   on the next machine.

Bumping a pin changes the env's hash by construction. That is the mechanism, not
a leak: new inputs, new output, same rule.

## Why this shape

- **Committed lock, pinned revs, hashed fetches**: `nix build` resolves nothing at
  build time. Determinism is content-addressing plus fixed inputs: the lock, the
  revs and the wheel hashes are all inputs, so the output path is a function of
  them alone. Verified below: the env's store paths deleted, rebuilt from
  scratch, came back identical.
- **Wheels only, cp312**: the whole env assembles in about 37 s with no compiler
  and no network after the first fetch. A source-build fallback would reintroduce
  exactly the drift this pipeline exists to remove.
- **One env, three surfaces**: the dev shell, the artifact and the flake check all
  run the same `appPythonEnv`, so "which Python ran my script?" has one answer.

## Provenance: what carried over from `2260206`'s document

That document described this pipeline in the abstract, against a different project
(its own tree's files were Strata's packaging, not the doc's `someProject`).
Carried over: the pipeline's shape (editable source, generator, committed lock,
uv2nix, namespaced venv), the overlay order, the python312 wheel rationale, the
pinned-rev gotcha, the projectName-must-match gotcha. Dropped or changed:
`someProject` becomes `scream` (it must match `pyproject.toml`'s name), the p2j
and jupyter HTML report plus the `xdg-open` launcher (nothing to open here), the
torch CPU index and the `numpy==1.26.4` example (this repo's actual set), bare
`builtins.fetchGit` becomes `pkgs.fetchgit` with hashes, and `Lock2LocalPkgs.sh`
(it lived in that tree only; this flake's `flake.lock` is committed as-is).

## Verified (18 Dec 2026, P2 `9cd7ea1`)

- `nix build .#pythonEnv`: 37 s, wheel fetches only, no compilation; the
  derivation's import check passed.
- Determinism: all five env store paths deleted (the three wheels, `scream-env`,
  `scream-python-env`), rebuilt from scratch, and the identical path came back:
  `/nix/store/0hqgws1nsbri3kh59yzqg8nr4kibh3x2-scream-python-env-0.1.0`. The main
  tree, checked out at a different commit, evals to the same path.
- The locked env runs: Python 3.12.16, numpy 2.5.3, jinja2 3.1.6, markupsafe
  3.0.3.
- Repo tools on it: `gen_iq2_tables.py` reproduces the committed
  `engine-q4e/src/q4e_iq2.cuh` byte-for-byte; `table_identity.py --rows 4` reports
  "VERDICT: IDENTICAL WEIGHTS" (pearson r 0.997167), M0's identity check
  re-verified on the locked interpreter.
- `nix flake check`: all checks passed (8.9 s); the protocol test runs on the
  locked python.
- `nix develop`: `python3` is the locked `scream-env/bin/python3`, 3.12.16.

## Commands

| Command | Effect |
|---------|--------|
| `nix build .#pythonEnv` | the locked env at `result/bin/scream-env/` (network on first run) |
| `nix develop` | dev shell: locked `python3` plus the engine toolchains |
| `./nix/update-lock.sh` | regenerate the lock files from `requirements.bak.txt` |
| `result/bin/scream-env/python3 <script>` | run a script in the locked venv |
| `nix flake check` | protocol test plus header check, on the locked interpreter |