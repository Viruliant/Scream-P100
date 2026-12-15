#!/usr/bin/env bash
# nix/q4e_test/protocol_test.sh: q4e's own test of Strata's engine line protocol, without a GPU.
#
# engine-q4e/serve/test_protocol.py talks to q4e-mock — the serving side (src/q4e_serve.cpp) over the
# toy engine (src/q4e_mock.cpp): the handshake, greedy replies, max_new, drafts that leave the reply
# unchanged, sampling with a seed, logit_bias, RESUME through the recurrent states' copies, STOP
# while writing and while reading, a STOP before a request line, refused lines, QUIT, and the
# --batch slots (sampled slots that draft as alone, a slot that fills and goes on in slot 0, extra
# slots of different sizes). Plain Python 3, no CUDA, no model, a few seconds.
#
# This is the one q4e_test example that runs on any machine, so it is what `nix flake check` runs
# (nix/package.nix's q4eProtocolTest); here it is the same test against the nix-built mock.
#
#   nix develop --command ./nix/q4e_test/protocol_test.sh
#   STRATA_Q4E_MOCK=/path/to/q4e-mock ./nix/q4e_test/protocol_test.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
cd "$ROOT"

MOCK=${STRATA_Q4E_MOCK:-}
if [ -z "$MOCK" ]; then
  printf 'protocol_test: nix build .#q4eMock\n'
  MOCK=$(nix build --no-link --print-out-paths .#q4eMock)/bin/q4e-mock
fi
[ -x "$MOCK" ] || { printf 'error: %s is not an executable q4e-mock\n' "$MOCK" >&2; exit 1; }

exec python3 engine-q4e/serve/test_protocol.py "$MOCK"
