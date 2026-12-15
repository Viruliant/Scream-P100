#!/usr/bin/env bash
# nix/q4e_test/end_service.sh [DATA] [--port N]: stop the q4e server the run_* scripts started.
#
# run.sh execs Strata's server, so DATA/q4e_test.pid holds the server itself. It gets SIGTERM, which Strata turns
# into its Ctrl+C path: STOP + QUIT to the engine, so the engine frees the cards itself (unpinning tens of GB can
# take a while; the wait is 90 s, then KILL). Before anything is signalled the pidfile's pid is checked to still be
# a server (a pid reused by something else is left alone, the file removed as stale), and the server's children are
# recorded so an engine orphaned by a server that dies mid-shutdown is terminated with its own process group -- the
# engine is its group's leader, so a group kill of the server could never reach it (15 Dec).
#
# With no DATA, both run scripts' defaults are tried in turn ($MODELS, then $MODELS/qwen4-35b): run_iq3s_Qwen4_35b.sh
# writes $MODELS/q4e_test.pid, run_q4e.sh's default directory is $MODELS/qwen4-35b -- the old script looked only at
# the latter, found no pidfile and left the server up (15 Dec: "nothing to stop" while port 8080 served). The port
# (default 8080) is checked free at the end, and the cards are shown with nvidia-smi.
#
#   nix develop --command ./nix/q4e_test/end_service.sh
#   nix develop --command ./nix/q4e_test/end_service.sh /data/iq3s-run --port 8080
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODELS=${SCREAM_MODELS:-/home/5dd578ff/shared/models}
PORT=${PORT:-8080}
DATA=
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT=${2:?--port N}; shift 2 ;;
    -h | --help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) [ "${1#-}" = "$1" ] || { printf 'error: unknown option %s\n' "$1" >&2; exit 1; }
       DATA=$1; shift ;;
  esac
done
cd "$ROOT"

# the pidfile's pid must still be a server: its cmdline says server.py (the engine's does not, nor anything else's
# on this box); a reused pid is not signalled
is_server() {
  local c
  c=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null) || return 1
  case "$c" in *server.py*) return 0 ;; *) return 1 ;; esac
}
# the server's children now (the engine is one): "pid ppid" lines over /proc, no pgrep needed
kids_of() {
  local d p
  for d in /proc/[0-9]*; do
    p=${d#/proc/}
    [ "$(awk '{print $4}' "$d/stat" 2>/dev/null)" = "$1" ] && printf '%s\n' "$p"
  done
  return 0
}
listening() { ss -tulpn 2>/dev/null | grep ":$PORT "; }

# where the pidfile is: as given, else every run script's default, first live server wins; stale files are removed
cands=()
if [ -n "$DATA" ]; then cands=("$DATA"); else cands=("$MODELS" "$MODELS/qwen4-35b"); fi
pidfile= pid=
for d in "${cands[@]}"; do
  pf=$d/q4e_test.pid
  [ -f "$pf" ] || continue
  pid=$(cat "$pf" 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && is_server "$pid"; then
    pidfile=$pf
    break
  fi
  printf 'q4e_test: stale %s (no server at pid %s); removing\n' "$pf" "${pid:-?}"
  rm -f "$pf"
done
if [ -z "$pidfile" ]; then
  printf 'q4e_test: nothing to stop (no live server; looked in %s)\n' "${cands[*]}"
  if command -v ss >/dev/null && [ -n "$(listening)" ]; then
    printf 'q4e_test: WARNING: something is still listening on port %s:\n' "$PORT" >&2
    listening >&2
    exit 1
  fi
  exit 0
fi

kids=$(kids_of "$pid" | tr '\n' ' ')
printf 'q4e_test: stopping %s (SIGTERM: Strata stops the engine itself -- STOP + QUIT, the cards freed)\n' "$pid"
kill -TERM "$pid"
for ((i = 0; i < 90; i++)); do
  kill -0 "$pid" 2>/dev/null || break
  sleep 1
done
if kill -0 "$pid" 2>/dev/null; then
  printf 'q4e_test: %s is still up after 90s, killing it\n' "$pid"
  kill -KILL "$pid"
  sleep 2
fi
rm -f "$pidfile"

# engines Strata's QUIT did not reach (a server killed mid-shutdown): each leads its own process group
for c in $kids; do
  kill -0 "$c" 2>/dev/null || continue
  printf 'q4e_test: engine %s outlived the server; terminating its process group\n' "$c"
  kill -TERM -- "-$c" 2>/dev/null || kill -TERM "$c"
  for ((i = 0; i < 30; i++)); do
    kill -0 "$c" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$c" 2>/dev/null; then
    kill -KILL -- "-$c" 2>/dev/null || kill -KILL "$c"
    sleep 2
  fi
done
printf 'q4e_test: stopped\n'

if command -v ss >/dev/null; then
  if [ -n "$(listening)" ]; then
    printf 'q4e_test: WARNING: something is still listening on port %s:\n' "$PORT" >&2
    listening >&2
  else
    printf 'q4e_test: port %s is free\n' "$PORT"
  fi
fi
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits || true
fi