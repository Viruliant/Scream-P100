# flake.nix — nix support for this tree: one flake that calls nix/package.nix and installs the
# split engine (strata-split-2) on NixOS. See nix/package.nix for what is built, nix/README.md for
# how to install and run it.
#
#   nix build                       # .#default: strata-split-2 (2 cards, sm_60, PF_JOB 96, fnx)
#   nix profile install .#default
#   nix build .#pythonEnv           # the locked Python env (uv2nix over nix/uv.lock, nix/nixpython.md)
#   nix develop                     # cmake/ninja/nvcc, the pinned llama.cpp headers and the locked python3
#   nix flake check                 # the engine's no-peer rule and the iq3s_x.cuh check
{
  description = "Scream P100: q4e (Qwen4-35B-A3B's engine) and strata-split-2, built with nix";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" ]; # the engine is Linux + CUDA only (engine/CMakeLists.txt)

      forAllSystems = f: nixpkgs.lib.genAttrs systems (system:
        f {
          inherit system;
          # CUDA 12.9 lives in nixpkgs' unfree set; nothing else here does.
          pkgs = import nixpkgs {
            inherit system;
            config.allowUnfree = true;
            config.cudaSupport = true;
          };
        });

      # `pkgs.callPackage` adds `override`/`overrideDerivation` and the two builders themselves; a
      # flake's packages are derivations, so those are filtered out.
      packagesFor = { pkgs, ... }:
        let pkg = pkgs.callPackage ./nix/package.nix { };
        in builtins.removeAttrs pkg [
          "override" "overrideDerivation" "mkEngine" "mkQ4e"
          "q4eProtocolTest" "cudaSet"
        ];
    in
    {
      packages = forAllSystems packagesFor;

      # nix flake check runs the cheap one: q4e's engine line protocol against q4e-mock, no GPU and
      # no model. The engines themselves are `nix build .#q4e` / `.#engine` (their install checks
      # run there: no peer access, libraries found, engine/src/iq3s_x.cuh against the pinned
      # checkout).
      checks = forAllSystems ({ pkgs, ... }:
        let pkg = pkgs.callPackage ./nix/package.nix { };
        in {
          q4e-protocol = pkg.q4eProtocolTest;
          iq3s-header = pkg.engine.passthru.tests.iq3s-header;
        });

      devShells = forAllSystems ({ pkgs, ... }:
        let pkg = pkgs.callPackage ./nix/package.nix { };
        in {
          default = pkgs.mkShell {
            # The same CUDA 12.9 the nix builds use (nix/package.nix's cudaSet): `cudaPackages` is
            # nixpkgs' newest set, 13.5 today, whose nvcc refuses sm_60 — setup.sh's picture encoder
            # would die on it (scripts/toolchain.sh, "a 12.x toolkit is needed"). The merged toolkit
            # root is the CUDA= that scripts/toolchain.sh wants; its bin/ has nvcc 12.9.
            #
            # The shell's python3 is the locked uv2nix env (nix/nixpython.md): numpy/jinja2 from
            # the committed uv.lock on python312, never nixpkgs' moving python3 — every Python
            # environment this flake provides is the deterministic one.
            packages = with pkgs;
              [ bash cmake ninja git diffutils pkg.cudaSet.cudatoolkit pkg.cudaSet.cuda_nvcc ]
              ++ [ pkg.engine.passthru.llamaCpp pkg.q4eMock pkg.pythonEnv.passthru.appPythonEnv ];
            shellHook = ''
              # build.sh's variables, from the same sources the nix build uses
              export STRATA_GGML_DIR="${pkg.engine.passthru.llamaCpp}"
              export LLAMA_COMMIT=${pkg.engine.passthru.llamaCppCommit}
              export STRATA_CUDA_ARCH=${pkg.engine.passthru.cudaArch}
              export Q4E_ARCH=${pkg.q4e.passthru.arch or "sm_60"}
              # CUDA=<toolkit root> and HOSTCXX, as scripts/toolchain.sh's pick_toolchain takes them:
              # nvcc 12.9's own host compiler (gcc 14), not the shell's (g++ 16 today)
              export CUDA="${pkg.cudaSet.cudatoolkit}"
              export HOSTCXX="${pkg.cudaSet.backendStdenv.cc}/bin/g++"
              export CUDACXX="$CUDA/bin/nvcc"
              echo "Scream P100 dev shell: q4e and strata-split-2's toolchains"
              echo "  nvcc: $(nvcc --version | tail -1)"
              echo "  strata-split's llama.cpp headers: STRATA_GGML_DIR=$STRATA_GGML_DIR ($LLAMA_COMMIT)"
              echo "  q4e-mock: $(command -v q4e-mock)  (python3 engine-q4e/serve/test_protocol.py)"
              echo "  python3: $(python3 --version 2>&1) at $(command -v python3) — uv2nix-locked (nix/nixpython.md)"
            '';
          };
        });

      # NixOS: put the engine on the system path. The engine links libcuda.so.1, which on NixOS is
      # the NVIDIA driver's (/run/opengl-driver/lib); the binary's wrapper adds that path, so
      # hardware.nvidia is all that has to be enabled.
      nixosModules.default = { config, lib, pkgs, ... }: {
        options.services.scream-p100 = {
          enable = lib.mkEnableOption "the Scream P100 engines (q4e, strata-split-2) on the system path";

          package = lib.mkOption {
            type = lib.types.package;
            default = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
            defaultText = lib.literalExpression "self.packages.\${system}.default (q4e)";
            description = "The engine package to install.";
          };
        };

        config = lib.mkIf config.services.scream-p100.enable {
          environment.systemPackages = [ config.services.scream-p100.package ];
        };
      };
    };
}
