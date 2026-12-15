#!/usr/bin/env bash
# nix/q4e_test/get_qwen4_35b.sh [DATA] [--models DIR] [--quant Q] [--engine E] [--check]:
# download Qwen4-35B-A3B and prepare a run directory with this tree's setup.sh — Strata v0.2.9's
# server, the model, the tokenizer, and q4e's two run configs (profile.json four chats at once,
# profile-one.json one chat).
#
# The model files go to MODELS, which defaults to /home/5dd578ff/shared/models. Keep them there: the
# models only run fast from that folder (README, "Quick start"; docs/Q4E.md). Whatever is already
# there is kept, so a second run downloads only what is missing.
#
# The engine is the nix build's: `nix build .#q4e`, linked into engine-q4e/build/q4e, where
# setup.sh looks for it (that folder is gitignored, engine-q4e/.gitignore). Set STRATA_Q4E to use
# another binary instead.
#
#   nix develop --command ./nix/q4e_test/get_qwen4_35b.sh                    # DATA and MODELS below
#   nix develop --command ./nix/q4e_test/get_qwen4_35b.sh /data/qwen4-35b
#   nix develop --command ./nix/q4e_test/get_qwen4_35b.sh --quant q5_k_xl
#   nix develop --command ./nix/q4e_test/get_qwen4_35b.sh --check            # what is still to do
#
# Running what it downloads needs two Tesla P100 and 64 GB of RAM; the download itself needs neither.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)

# where the models live: the shared folder, so the engine reads them at full speed
MODELS=${SCREAM_MODELS:-/home/5dd578ff/shared/models}
DATA=${SCREAM_Q4E_DATA:-$MODELS/qwen4-35b}
QUANT=q4_k_xl
ENGINE=q4e
CHECK=

while [ $# -gt 0 ]; do
  case "$1" in
    --models) MODELS=${2:?--models DIR}; shift 2 ;;
    --quant) QUANT=${2:?--quant q4_k_xl|q5_k_xl|q3_k_xl|abliterated}; shift 2 ;;
    --engine) ENGINE=${2:?--engine q4e|split}; shift 2 ;;
    --check) CHECK=1; shift ;;
    -h | --help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) [ "${1#-}" = "$1" ] || { printf 'error: unknown option %s\n' "$1" >&2; exit 1; }
       DATA=$1; shift ;;
  esac
done

cd "$ROOT"
mkdir -p "$MODELS"
printf 'q4e_test: models in %s\nq4e_test: run directory in %s\n' "$MODELS" "$DATA"

args=(--model qwen4_35b --engine "$ENGINE" --models "$MODELS")
[ "$QUANT" = q4_k_xl ] || args+=(--quant "$QUANT")
[ -n "$CHECK" ] && args+=(--check)

if [ "$ENGINE" = q4e ] && [ -z "$CHECK" ]; then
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
