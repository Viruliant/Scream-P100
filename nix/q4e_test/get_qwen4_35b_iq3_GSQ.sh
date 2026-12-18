#!/usr/bin/env bash
# nix/q4e_test/get_qwen4_35b_iq3_GSQ.sh [DATA] [--models DIR] [--check]:
# download ISTA-DASLab's Qwen4-35B-A3B-GSQ-RCO IQ3_S and prepare the run directory with this tree's
# setup.sh --model qwen4_35b --quant gsq_rco (docs/IQ3_S_Q4E_PLAN.md, M0-M5): Strata v0.2.9's server,
# the model, the tokenizer, and the q4e run config.
#
# The model files go to MODELS, the regular q4k directory where get_qwen4_35b.sh already puts the
# UD-Q4_K_XL files (default /home/5dd578ff/shared/models; keep them there, the models only run fast
# from that folder, README "Quick start"). setup.sh's gsq_rco target downloads ISTA's shard 1 (pinned
# at the revision this repo verified twice, docs/IQ3_S_Q4E_PLAN.md) and the IQ4_NL PLE table that
# shard 2 symlinks to (M0: the same weights as ISTA's BF16 table, r 0.997103,
# so the 40.96 GB BF16 file is not downloaded), Unsloth's mmproj-F16.gguf and the tokenizer; strata-
# v0.2.9 and the picture encoder come with them. Whatever is already there is kept, so a second run
# downloads only what is missing.
#
# The engine is the nix build's: `nix build .#q4e`, linked into engine-q4e/build/q4e, where setup.sh
# looks for it (that folder is gitignored, engine-q4e/.gitignore). Set STRATA_Q4E to use another
# binary instead.
#
#   nix develop --command ./nix/q4e_test/get_qwen4_35b_iq3_GSQ.sh         # the IQ3_S run, on its own
#   nix develop --command ./nix/q4e_test/get_qwen4_35b_iq3_GSQ.sh --check # what is still to do
#   nix build .#q4e && nix develop --command ./nix/q4e_test/run_iq3s_Qwen4_35b.sh   # serve + smoke
#   nix develop --command ./nix/q4e_test/end_service.sh                   # stop it again
#
# get_qwen4_35b.sh downloads the separate UD-Q4_K_XL model; the IQ3_S run does not need it
# (gsq_rco brings the PLE table shard 2 symlinks to, with the tokenizer, strata and encoder).
#
# Running the model needs two Tesla P100 and 64 GB of RAM; the download needs neither.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)

# where the models live: the shared folder, so the engine reads them at full speed
MODELS=${SCREAM_MODELS:-/home/5dd578ff/shared/models}
DATA=${SCREAM_Q4E_DATA:-$MODELS/qwen4-35b}
CHECK=

while [ $# -gt 0 ]; do
  case "$1" in
    --models) MODELS=${2:?--models DIR}; shift 2 ;;
    --check) CHECK=1; shift ;;
    -h | --help) sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) [ "${1#-}" = "$1" ] || { printf 'error: unknown option %s\n' "$1" >&2; exit 1; }
       DATA=$1; shift ;;
  esac
done

cd "$ROOT"
mkdir -p "$MODELS"
printf 'q4e_test: models in %s\nq4e_test: run directory in %s\n' "$MODELS" "$DATA"

args=(--model qwen4_35b --quant gsq_rco --engine q4e --models "$MODELS")
[ -n "$CHECK" ] && args+=(--check)

if [ -z "$CHECK" ]; then
  # setup.sh dies without an engine at engine-q4e/build/q4e (setup.sh, "no $EXE"); the nix build's
  # is linked there, so nothing is compiled by hand
  Q4E=${STRATA_Q4E:-}
  if [ -z "$Q4E" ]; then
    printf 'q4e_test: nix build .#q4e (6-10 minutes the first time)\n'
    OUT=$(nix build --no-link --print-out-paths .#q4e)
    Q4E=$OUT/bin/q4e
  fi
  [ -x "$Q4E" ] || { printf 'error: %s is not an executable q4e\n' "$Q4E" >&2; exit 1; }
  mkdir -p engine-q4e/build
  ln -sfn "$Q4E" engine-q4e/build/q4e
  printf 'q4e_test: engine %s\n' "$Q4E"
fi

exec bash setup.sh "$DATA" "${args[@]}"