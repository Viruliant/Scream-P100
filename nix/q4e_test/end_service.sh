#!/usr/bin/env bash
# nix/q4e_test/end_service.sh [DATA]: stop the q4e server nix/q4e_test/run_q4e.sh started.
#
# run.sh execs Strata's server, so the pid in DATA/q4e_test.pid is the server itself; it is killed
# and the cards are checked with nvidia-smi once it is gone (run.sh, "Stop it with Ctrl+C").
#
#   nix develop --command ./nix/q4e_test/end_service.sh
#   nix develop --command ./nix/q4e_test/end_service.sh /data/qwen4-35b
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
DATA=${1:-${SCREAM_Q4E_DATA:-${SCREAM_MODELS:-/home/5dd578ff/shared/models}/qwen4-35b}}
case "$1" in
  -h | --help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac
cd "$ROOT"

PIDFILE=$DATA/q4e_test.pid
if [ ! -f "$PIDFILE" ]; then
  printf 'q4e_test: no %s; nothing to stop.\n' "$PIDFILE"
  exit 0
fi
pid=$(cat "$PIDFILE")
if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
  printf 'q4e_test: no process %s; removing %s.\n' "${pid:-?}" "$PIDFILE"
  rm -f "$PIDFILE"
  exit 0
fi

printf 'q4e_test: stopping %s (the server in the process group)\n' "$pid"
# the server's own children (the engine, Strata's workers) go with its process group
kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
for ((i = 0; i < 60; i++)); do
  kill -0 "$pid" 2>/dev/null || break
  sleep 1
done
if kill -0 "$pid" 2>/dev/null; then
  printf 'q4e_test: %s is still up after 60s, killing it\n' "$pid"
  kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid"
  sleep 2
fi
rm -f "$PIDFILE"
printf 'q4e_test: stopped\n'

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits || true
fi
