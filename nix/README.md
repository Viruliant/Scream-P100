# Nix Quick Start

`git clone` this repo then:

```bash
# download with
cd /path/to/Scream-P100 && nix develop --command ./nix/q4e_test/get_qwen4_35b.sh /path/to/save/model
# run with
cd /path/to/Scream-P100 && nix develop --command ./nix/q4e_test/run_q4e.sh       /path/to/save/model
# cleanly end with:
cd /path/to/Scream-P100 && nix develop --command ./nix/q4e_test/end_service.sh
```

## Details

`flake.nix` calls `nix/package.nix`, which builds and installs this tree's engines with nix: **q4e**,
our own engine for Qwen4-35B-A3B (the priority), and **strata-split-2**, the split engine. Each
build is its `build.sh`, from the same sources, with nothing downloaded or compiled at run time.

| | `build.sh` | nix |
|---|---|---|
| sources | the working tree | `engine-q4e/` for q4e; `CMakeLists.txt`, `engine/`, `third_party/`, `scripts/` for strata-split (a `fileset`, so `.git` and `build*/` stay out) |
| llama.cpp headers | `git fetch` at `3cf03257…` into `third_party/llama.cpp` | `fetchzip` of the same commit at the same hash (strata-split only) |
| nvcc, host compiler | `CUDA=` / `HOSTCXX=` from the system | `cudaPackages_12_9.backendStdenv` (CUDA 13 dropped sm_60, so 12.9 is the last that builds a P100) |
| flags | q4e: `nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++ -diag-suppress 177`; split: CMake Release, `-DCMAKE_CUDA_ARCHITECTURES=60 -DSTRATA_SPLIT_ARCH=60 -DSTRATA_SPLIT_CARDS=2 -DSTRATA_SPLIT_PF_JOB=96 -DSCREAM_MODEL=fnx` | the same, from the arguments of `mkQ4e` / `mkEngine` |
| checks after the build | — | q4e: `engine-q4e/serve/test_protocol.py` against `q4e-mock` (no GPU). split: no peer-access call reachable, libraries found, `engine/src/iq3s_x.cuh` against the pinned checkout's `vecdotq.cuh` |

## Install

```console
$ nix build                        # .#default: q4e
$ nix profile install .#default    # into ~/.nix-profile, then run q4e
$ nix build .#engine               # strata-split-2
$ nix develop                      # nvcc, cmake/ninja, the pinned llama.cpp headers, q4e-mock
$ nix flake check                  # q4e's protocol test and the iq3s_x.cuh check (no GPU)
```

On NixOS, add the engine to the system path (it links `libcuda.so.1`, which the wrapper resolves
through `/run/opengl-driver/lib`, so `hardware.nvidia` is the only other requirement):

```nix
{ inputs, ... }:
{
  imports = [ inputs.scream-p100.nixosModules.default ];
  services.scream-p100.enable = true;
}
```

## Packages and variants

| attribute | what |
|---|---|
| `.#default`, `.#q4e` | **q4e**, for two Tesla P100 (sm_60): `nix run .#q4e` |
| `.#q4e-titan` | q4e for Titan Xp and other GP102 cards (sm_61, `-DQ4E_TITAN`) |
| `.#q4eMock` | q4e's serving side over the toy engine: `test_protocol.py` talks to it, no GPU |
| `.#engine`, `.#split` | `strata-split-2`, fnx, 2 cards, sm_60, PF_JOB 96 (build.sh's production build) |
| `.#engine-q35` | strata-split-2 for the Qwen4-35B-A3B geometry (`-DSCREAM_MODEL=q35`) |
| `.#engine-3-cards` | `strata-split-2` and `strata-split-3` |
| `.#engine-pfjob-64` | prompt-path jobs of 64 rows instead of 96 |

Anything else is the builders' arguments — the knobs the two `build.sh` scripts expose:

```nix
pkg = pkgs.callPackage ./nix/package.nix { };
pkg.mkQ4e { arch' = "sm_61"; nvccFlags' = [ "-DQ4E_MAXPOS=40960" ]; };   # Q4E_NVFLAGS
pkg.mkEngine { model' = "q35"; cards' = [ 2 3 ]; pfJob' = 64; };         # build.sh's MODEL/PF_JOB
```

The CUDA package set is the `cudaSet` argument, not `cudaPackages`: `pkgs.callPackage` fills in every
parameter whose name is also an attribute of `pkgs`, so a parameter called `cudaPackages` would
silently become nixpkgs' newest set (13.5 today, which has no sm_60).

## Starting q4e: `nix/q4e_test/`

`nix/q4e_test/` has the examples for bringing the engine up, in the shape of the `example-commit`
branch's `nix/new_tests`:

| | |
|---|---|
| `get_qwen4_35b.sh` | `setup.sh --model qwen4_35b --engine q4e --models /path/to/save/model` — Strata's server, the model, the tokenizer, both run configs; the nix-built q4e is linked where `setup.sh` looks for it |
| `run_q4e.sh` | starts the server in the background, waits for `/health`, asks the smoke question |
| `end_service.sh` | stops it and checks the cards with `nvidia-smi` |
| `protocol_test.sh` | q4e's engine line protocol against `q4e-mock`: no GPU, no model, a few seconds |

**The models have to be in `/path/to/save/model`** for any of them to run fast; that is
where every script looks by default (`SCREAM_MODELS`, or `--models DIR`). See
[nix/q4e_test/README.md](nix/q4e_test/README.md).

`nix develop` gives cmake, ninja, nvcc **12.9** (`pkg.cudaSet.cudatoolkit`'s `bin/`, on PATH), git,
python3, the pinned llama.cpp headers and `q4e-mock`, with `STRATA_GGML_DIR`, `LLAMA_COMMIT`,
`STRATA_CUDA_ARCH`, `Q4E_ARCH`, `CUDA` (the merged 12.9 toolkit root) and `HOSTCXX` (nvcc 12.9's
own g++, gcc 14) set — so `scripts/toolchain.sh`'s `pick_toolchain` passes and `bash build.sh`,
`bash engine-q4e/build.sh`, `setup.sh` and the nix builds all see the same tree. `nix develop`'s
`cudaPackages` would be nixpkgs' newest set (13.5, whose nvcc refuses sm_60); it is not used.

## What is not here

* The engines need a model and two P100s to run; nix builds and installs the binaries, it does not
  fetch weights. `setup.sh`, `run.sh` and `profile/` still do that part — `nix/q4e_test/` is the
  nix-driven way through them.
* The HIP build (`-DSTRATA_ENABLE_HIP=ON`, gfx1201) is not packaged: this flake's `systems` is
  `x86_64-linux` and the engine's own `CMakeLists.txt` needs the rest of the Strata tree for HIP.
* `build.sh --32g`'s patched engine (`engine-32g/*.py`) is not a package either; it needs a python
  pass over a copy of `engine/` first.
