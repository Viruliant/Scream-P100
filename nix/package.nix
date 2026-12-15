# nix/package.nix — builds and installs this tree's engines with nix: q4e (Qwen4-35B-A3B's engine,
# the priority) and strata-split-2 (the split engine), plus q4e-mock and q4e's protocol test.
#
# Nothing here downloads, pip-installs or compiles a model at run time: the sources are the ones in
# this repository, strata-split's llama.cpp headers are fetched at the commit build.sh pins, and nvcc
# comes from nixpkgs' CUDA 12.9 (CUDA 13 dropped sm_60, so a P100 cannot use pkgs.cudaPackages).
#
# Usage:
#   nix build                       # .#default: q4e, for two Tesla P100 (sm_60)
#   nix build .#q4e-titan           # the same for Titan Xp and other GP102 cards (sm_61)
#   nix build .#engine              # strata-split-2, 2 cards, sm_60, PF_JOB 96
#   nix build .#engine-q35          # strata-split-2 for the Qwen4-35B-A3B geometry
#   nix profile install .#default   # install into the user profile
#   nix develop                     # nvcc, cmake/ninja and the pinned llama.cpp headers
#   nix flake check                 # q4e's protocol test (no GPU) and the engine's checks
#
# Variants (the knobs the two build.sh scripts expose):
#   pkg = pkgs.callPackage ./nix/package.nix { };
#   pkg.mkQ4e { arch' = "sm_61"; nvccFlags' = [ "-DQ4E_MAXPOS=40960" ]; };
#   pkg.mkEngine { model' = "q35"; cards' = [ 2 3 ]; pfJob' = 64; cudaArch' = "61"; };
#
# Each build is its build.sh: q4e is nvcc over three files with -O3 -std=c++17 -arch=<arch> -ccbin
# <g++> -diag-suppress 177 (and -DQ4E_TITAN for sm_61); strata-split is CMake in Release with
# -DCMAKE_CUDA_ARCHITECTURES=<cudaArch>, STRATA_SPLIT_ARCH the same, STRATA_SPLIT_CARDS and
# STRATA_SPLIT_PF_JOB from the arguments and SCREAM_MODEL from `model`. build.sh's own post-build
# checks are kept as checks: strata-split's binary must not be able to call a CUDA peer-access
# function, it must find its libraries, and engine/src/iq3s_x.cuh must still be what the pinned
# checkout's vecdotq.cuh gives; q4e's serving side is checked by engine-q4e/serve/test_protocol.py.

{ pkgs ? import <nixpkgs> { }
, lib ? pkgs.lib
, # CUDA 12.x: CUDA 13 removed sm_60 (Tesla P100).
  # Not called `cudaPackages` on purpose: `pkgs.callPackage` fills in every parameter whose name is
  # also an attribute of `pkgs`, so a parameter called `cudaPackages` would silently become
  # nixpkgs' newest set (13.5 today, which has no sm_60) instead of this default. Override with
  # `cudaSet = pkgs.cudaPackages_12_x`.
  cudaSet ? pkgs.cudaPackages_12_9
  # q4e's architecture: sm_60 (two Tesla P100, the default) or sm_61 (Titan Xp and other GP102
  # cards, which need -DQ4E_TITAN; docs/Q4E.md, "Titan Xp")
, q4eArch ? "sm_60"
  # q4e's extra nvcc flags (Q4E_NVFLAGS in engine-q4e/build.sh)
, q4eNvccFlags ? [ ]
, # compute capability the kernels are built for; the engine refuses any other card
  cudaArch ? "60"
, # card counts to build (build.sh builds 2; 3 and 4 have not been run with the host exchange)
  cards ? [ 2 ]
, # rows of one expert per prompt-path job, a compile-time constant: 96 or 64
  pfJob ? 96
, # the model geometry: "fnx" (Qwen3.8-Flash-Next) or "q35" (Qwen4-35B-A3B)
  model ? "fnx"
, # the llama.cpp commit build.sh pins (its ggml-cuda headers are the only thing used, ggml is not built)
  llamaCppCommit ? "3cf03257f219afbe7334045ff7c6a06ac68c627d"
  # fetchzip's hash is of the unpacked tree (the tarball itself hashes to
  # sha256-wHbXU0r6Dl0OwqDUJbEeeRwW894NcnIhrqBxzvFWooA=, `nix store prefetch-file`)
, llamaCppHash ? "sha256-SRGoXa+4ACBCB3eaG9XFYhMN1i0FyPEy9Rrer+dFGYI="
, # this repository has no version file of its own; bump by hand when a release is cut
  version ? "0.1.0"
}:

let
  inherit (pkgs) stdenv;

  # nvcc 12.9's host compiler is the one nixpkgs keeps with the CUDA package set.
  cudaStdenv = cudaSet.backendStdenv;

  # Only what each build reads, as its own fileset: .git, build*/, and the rest of the tree stay out
  # of the derivations' inputs. strata-split needs the CMake tree and the NOTICE files it quotes; q4e
  # is one CUDA file and two C++ files, and needs neither.
  splitSrc = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../CMakeLists.txt
      ../engine
      ../third_party
      ../scripts
      ../nix
      ../LICENSE
      ../NOTICE.md
    ];
  };

  q4eSrc = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../engine-q4e
      ../scripts
      ../LICENSE
      ../NOTICE.md
    ];
  };

  # The pinned llama.cpp checkout (headers only; build.sh fetches the same commit).
  llamaCpp = pkgs.fetchzip {
    url = "https://github.com/ggml-org/llama.cpp/archive/${llamaCppCommit}.tar.gz";
    hash = llamaCppHash;
  };

  ggmlDir = "${llamaCpp}";

  mkEngine =
    { model' ? model
    , cards' ? cards
    , pfJob' ? pfJob
    , cudaArch' ? cudaArch
    , extraCmakeFlags ? [ ]
    }:
    let
      pname = "strata-split-${model'}-${toString (lib.length cards')}-${cudaArch'}";
      target = "strata-split-${toString (lib.head cards')}";
    in
    cudaStdenv.mkDerivation (finalAttrs: {
      inherit pname version;

      src = splitSrc;

      nativeBuildInputs = [
        pkgs.cmake
        pkgs.ninja
        pkgs.makeWrapper
        pkgs.binutils # nm: the install check reads the binary's undefined symbols
        cudaSet.cuda_nvcc
      ];

      buildInputs = [
        cudaSet.cudatoolkit # the merged CUDA root: nvcc's headers, cublas, the driver stubs
        cudaSet.libcublas
      ];

      cmakeFlags = [
        "-DCMAKE_BUILD_TYPE=Release"
        "-DSTRATA_BUILD_TESTS=OFF"
        "-DSTRATA_ENABLE_SYCL=OFF"
        "-DSCREAM_ENGINE_DIR=${placeholder "src"}/engine"
        "-DCMAKE_CUDA_ARCHITECTURES=${cudaArch'}"
        "-DSTRATA_SPLIT_ARCH=${cudaArch'}"
        "-DSTRATA_SPLIT_CARDS=${lib.concatStringsSep ";" (map toString cards')}"
        "-DSTRATA_SPLIT_PF_JOB=${toString pfJob'}"
        "-DSCREAM_MODEL=${model'}"
        "-DSTRATA_GGML_DIR=${ggmlDir}"
      ] ++ extraCmakeFlags;

      # build.sh builds one target, not every target of the tree.
      buildPhase = ''
        runHook preBuild
        cmake --build . -j"''${NIX_BUILD_CORES:-1}" --target ${target}
        runHook postBuild
      '';

      installPhase = ''
        runHook preInstall
        install -Dm755 split/${target} "$out/bin/${target}"
        # libcuda.so.1 (the driver) is not in the nix store: on NixOS it lives under
        # /run/opengl-driver, so the binary is wrapped to find it, and to find the store's own
        # libraries (cublas, cudart) explicitly rather than through RPATH only.
        wrapProgram "$out/bin/${target}" \
          --prefix LD_LIBRARY_PATH : /run/opengl-driver/lib
        runHook postInstall
      '';

      # build.sh's checks on the result, run here instead of after the build.
      doInstallCheck = true;
      installCheckPhase = ''
        runHook preInstallCheck
        # 1. no card may write into another card's memory: no peer-access call may be reachable
        peers=$(nm -D --undefined-only "$out/bin/${target}" | grep -i peer || true)
        if [ -n "$peers" ]; then
          echo "$peers" >&2
          echo "${target} can call a CUDA peer-access function; this engine must not" >&2
          exit 1
        fi
        # 2. the binary finds its libraries
        missing=$(ldd "$out/bin/${target}" | grep "not found" || true)
        if [ -n "$missing" ]; then
          echo "$missing" >&2
          exit 1
        fi
        runHook postInstallCheck
      '';

      passthru = {
        inherit llamaCpp llamaCppCommit cudaArch model version;
        # engine/src/iq3s_x.cuh must be what the pinned checkout's vecdotq.cuh gives (build.sh
        # compares them before building; here it is a check of its own).
        tests.iq3s-header = pkgs.runCommand "iq3s-header-${finalAttrs.pname}" {
          nativeBuildInputs = [ pkgs.bash pkgs.diffutils ];
        } ''
          bash ${splitSrc}/scripts/gen_iq3s_x.sh ${ggmlDir} "$TMPDIR/iq3s_x.cuh"
          diff -u ${splitSrc}/engine/src/iq3s_x.cuh "$TMPDIR/iq3s_x.cuh" > "$out" || exit 1
          echo "engine/src/iq3s_x.cuh matches the pinned checkout" >> "$out"
        '';
      };

      meta = with lib; {
        description = "strata-split: the split engine for ${model'} on ${toString (lib.length cards')} card(s), sm_${cudaArch'}";
        longDescription = ''
          strata-split-${toString (lib.head cards')}: every layer of the model split across ${lib.concatStringsSep ", " (map toString cards')} card(s),
          the sums exchanged through pinned host memory only (no CUDA peer access, which the
          install check above refuses to let through). Built for sm_${cudaArch'}; the engine refuses
          a card of any other architecture.
        '';
        mainProgram = target;
        platforms = platforms.linux;
        license = licenses.mit;
      };
    });

  # -- q4e -------------------------------------------------------------------
  # Our own engine for Qwen4-35B-A3B (engine-q4e/), Qwen4-35B-A3B's default since 8 Dec 2026. No
  # CMake and no third-party code: engine-q4e/build.sh runs nvcc over three files, and that is all
  # this does. src/q4e.cu is one large translation unit — 6-10 minutes on one core, ~3 GB of RAM.
  mkQ4e =
    { arch' ? q4eArch
    , nvccFlags' ? q4eNvccFlags
    }:
    let
      # engine-q4e/build.sh: -DQ4E_TITAN for the GP102 cards (sm_61), Q4E_NVFLAGS for anything else
      titan = lib.elem arch' [ "sm_61" "61" ];
      nvcc = "${cudaSet.cuda_nvcc}/bin/nvcc";
      # nvcc's -ccbin, as build.sh's HOSTCXX: the compiler nixpkgs keeps with this CUDA set
      # (12.9's is gcc 14), not the tree's default stdenv's
      hostCxx = "${cudaStdenv.cc}/bin/g++";
      flags = lib.concatStringsSep " " ([
        "-O3"
        "-std=c++17"
        "-arch=${arch'}"
        "-ccbin ${hostCxx}"
        "-diag-suppress 177"
      ] ++ lib.optionals titan [ "-DQ4E_TITAN" ] ++ nvccFlags');
    in
    cudaSet.backendStdenv.mkDerivation (finalAttrs: {
      pname = "q4e";
      version = version;

      src = q4eSrc;

      nativeBuildInputs = [
        cudaSet.cuda_nvcc
        pkgs.makeWrapper
      ];

      buildInputs = [ cudaSet.cudatoolkit ];

      buildPhase = ''
        runHook preBuild
        mkdir -p obj
        NV="${nvcc} ${flags}"
        # the two host files beside the long CUDA compile, as build.sh does
        $NV -c -o obj/gguf_min.o engine-q4e/src/gguf_min.cpp &
        P1=$!
        $NV -c -o obj/q4e_serve.o engine-q4e/src/q4e_serve.cpp &
        P2=$!
        $NV -c -o obj/q4e.o engine-q4e/src/q4e.cu
        wait "$P1" || { echo "engine-q4e/src/gguf_min.cpp did not compile" >&2; exit 1; }
        wait "$P2" || { echo "engine-q4e/src/q4e_serve.cpp did not compile" >&2; exit 1; }
        $NV -o q4e obj/q4e.o obj/gguf_min.o obj/q4e_serve.o
        runHook postBuild
      '';

      installPhase = ''
        runHook preInstall
        install -Dm755 q4e "$out/bin/q4e"
        # libcuda.so.1 (the driver) is not in the nix store: on NixOS it lives under
        # /run/opengl-driver
        wrapProgram "$out/bin/q4e" --prefix LD_LIBRARY_PATH : /run/opengl-driver/lib
        runHook postInstall
      '';

      passthru = {
        inherit version;
        arch = arch';
        titan = titan;
        # the engine's own protocol test, against q4e-mock: no GPU, no model, a few seconds
        tests.protocol = q4eProtocolTest;
      };

      meta = with lib; {
        description = "q4e: our own engine for Qwen4-35B-A3B, built for ${arch'}";
        longDescription = ''
          q4e: the engine this repository wrote from scratch for Qwen4-35B-A3B — its own CUDA
          kernels, GGUF reader and Strata's engine line protocol, served by Strata v0.2.9's server.
          One chat at a time or four at once (profile.json / profile-one.json); built for ${arch'}
          (${if titan then "Titan Xp and other GP102 cards, -DQ4E_TITAN" else "two Tesla P100"}).
          Needs 64 GB of RAM and about 40 GB of model files (docs/Q4E.md).
        '';
        mainProgram = "q4e";
        platforms = platforms.linux;
        license = licenses.mit;
      };
    });

  # q4e-mock: the serving side (src/q4e_serve.cpp) over the toy engine (src/q4e_mock.cpp), with the
  # host compiler. No CUDA, no GPU, no model — what engine-q4e/serve/test_protocol.py talks to.
  q4eMock = stdenv.mkDerivation {
    pname = "q4e-mock";
    inherit version;

    src = q4eSrc;

    buildPhase = ''
      runHook preBuild
      ${stdenv.cc}/bin/g++ -O2 -std=c++17 -Wall -Wextra -pthread \
        -o q4e-mock engine-q4e/src/q4e_serve.cpp engine-q4e/src/q4e_mock.cpp
      runHook postBuild
    '';

    installPhase = ''
      runHook preInstall
      install -Dm755 q4e-mock "$out/bin/q4e-mock"
      runHook postInstall
    '';

    meta = with lib; {
      description = "q4e-mock: q4e's serving side over a toy engine, for its protocol test";
      mainProgram = "q4e-mock";
      platforms = platforms.linux;
      license = licenses.mit;
    };
  };

  # engine-q4e/serve/test_protocol.py: Strata's engine line protocol as q4e speaks it, against
  # q4e-mock. Plain Python 3, no GPU, no model — it runs anywhere, so `nix flake check` runs it.
  q4eProtocolTest = pkgs.runCommand "q4e-protocol-test" {
    nativeBuildInputs = [ pkgs.python3 q4eMock ];
  } ''
    python3 ${q4eSrc}/engine-q4e/serve/test_protocol.py ${q4eMock}/bin/q4e-mock
    echo "q4e's engine line protocol: 16 of 16 passed" > "$out"
  '';

in
rec {
  inherit mkEngine mkQ4e;

  # The CUDA 12.9 package set every build here uses, so `nix develop` can put the same toolkit on
  # PATH (flake.nix's devShells). Not a package: the flake filters it out.
  inherit cudaSet;

  # -- q4e: the priority ----------------------------------------------------
  # Qwen4-35B-A3B's engine since 8 Dec 2026, so .#default is q4e; `nix run .#q4e` and the NixOS
  # module install it. engine-q4e/serve/test_protocol.py runs against q4e-mock, no GPU needed.
  q4e = mkQ4e { };
  q4e-titan = mkQ4e { arch' = "sm_61"; };
  inherit q4eMock q4eProtocolTest;

  # -- strata-split-2: the other engine --------------------------------------
  # .#engine and .#split are the same derivation: build.sh's production build
  engine = mkEngine { };
  split = engine;
  engine-fnx = mkEngine { model' = "fnx"; };
  engine-q35 = mkEngine { model' = "q35"; };
  engine-3-cards = mkEngine { cards' = [ 2 3 ]; };
  engine-pfjob-64 = mkEngine { pfJob' = 64; };

  default = q4e;
}
