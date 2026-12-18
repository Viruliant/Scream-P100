#!/usr/bin/env bash
# nix/q4e_test/run_iq3s_Qwen4_35b.sh [DATA] [--port N] [--host ADDR] [--config FILE] [--strata DIR]:
# run_q4e.sh's smoke test on ISTA-DASLab's GSQ-RCO IQ3_S (docs/IQ3_S_Q4E_PLAN.md, M5): the engine
# nix build .#q4e just produced, serving that model through a runtime copy of profile/iq3s_profile.json
# whose "exe" is repointed at the fresh build (the committed profile carries the old store path).
#
# DATA is the run directory: the generated iq3s_profile.json, the log and the pid go there. The model
# stays where it is, the regular q4k directory /home/5dd578ff/shared/models/ (shard 1 ISTA's IQ3_S,
# shard 2 the M0 symlink to the IQ4_NL PLE table; get_qwen4_35b_iq3_GSQ.sh puts them there). The server runs in the background, its log in DATA/logs/q4e_test.log
# and its pid in DATA/q4e_test.pid; nix/q4e_test/end_service.sh stops it. The engine loads in about
# five minutes, so the script waits up to STRATA_WAIT seconds (900 by default) for /health, failing fast with the log's
# tail if the server's process dies on the way (15 Dec, M5's dry run).
#
#   nix build .#q4e && nix develop --command ./nix/q4e_test/run_iq3s_Qwen4_35b.sh
#   nix build .#q4e && nix develop --command ./nix/q4e_test/run_iq3s_Qwen4_35b.sh /data/iq3s-run
#   STRATA_Q4E=/path/to/q4e nix develop --command ./nix/q4e_test/run_iq3s_Qwen4_35b.sh   # another engine
#
# The smoke question is the one nix/new_tests uses: "Who is the 1st president of the United States",
# greedy, and the answer must contain "george washington" with finish_reason "stop".
#
# If this fails and you want the old engine back: git log --graph --oneline --decorate -n 30, find the
# last commit before the IQ3_S work (before_iq3_s), then
#   git checkout before_iq3_s && nix build .#q4e && nix develop --command ./nix/q4e_test/run_q4e.sh DATA
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)

MODELS=${SCREAM_MODELS:-/home/5dd578ff/shared/models}
DATA=${SCREAM_Q4E_DATA:-$MODELS/qwen4-35b}
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}
CFG=
STRATA_DIR=${SCREAM_STRATA:-}
WAIT=${STRATA_WAIT:-900}

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT=${2:?--port N}; shift 2 ;;
    --host) HOST=${2:?--host ADDRESS}; shift 2 ;;
    --config) CFG=${2:?--config FILE}; shift 2 ;;
    --strata) STRATA_DIR=${2:?--strata DIR}; shift 2 ;;
    -h | --help) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) [ "${1#-}" = "$1" ] || { printf 'error: unknown option %s\n' "$1" >&2; exit 1; }
       DATA=$1; shift ;;
  esac
done

cd "$ROOT"

# the engine is the build just made: nix build .#q4e's result, or STRATA_Q4E
Q4E=${STRATA_Q4E:-$ROOT/result/bin/q4e}
[ -x "$Q4E" ] || {
  printf 'error: no engine at %s; run nix build .#q4e first (or set STRATA_Q4E).\n' "$Q4E" >&2
  exit 1; }

# the config: --config as given, or a runtime copy of the committed iq3s profile with "exe" repointed
if [ -z "$CFG" ]; then
  mkdir -p "$DATA"
  CFG=$DATA/iq3s_profile.json
  python3 - "$ROOT/profile/iq3s_profile.json" "$Q4E" "$CFG" <<'PY'
import json, sys
src, exe, dst = sys.argv[1:4]
c = json.load(open(src))
c["exe"] = exe
with open(dst, "w") as f:
    json.dump(c, f, indent=1)
    f.write("\n")
PY
fi
[ -f "$CFG" ] || { printf 'error: no %s\n' "$CFG" >&2; exit 1; }

# the model: both shards beside each other, the second the symlink to the IQ4_NL PLE table (M0)
native=$(python3 -c 'import json, sys; a = json.load(open(sys.argv[1]))["args"]; print(a[a.index("--native") + 1])' "$CFG")
shard2=$(dirname "$native")/$(basename "$native" | sed 's/-00001-of-/-00002-of-/')
[ -e "$native" ] || { printf 'error: no %s (the profile --native path)\n' "$native" >&2; exit 1; }
[ -e "$shard2" ] || {
  printf 'error: no %s; the PLE table shard must sit beside shard 1 (M0 symlinked it)\n' "$shard2" >&2
  exit 1; }

mkdir -p "$DATA/logs"
LOG=$DATA/logs/q4e_test.log
PIDFILE=$DATA/q4e_test.pid

health() { curl -fsS --max-time 3 "http://$HOST:$PORT/health" >/dev/null 2>&1; }

if health; then
  printf 'iq3s_test: something is already serving on %s:%s; %s to stop it first.\n' "$HOST" "$PORT" "$HERE/end_service.sh" >&2
  exit 1
fi

# Strata's server: DATA's own when there is one (get_qwen4_35b.sh's run directories), else the shared
# one beside the models; SCREAM_STRATA / --strata override
if [ -z "$STRATA_DIR" ]; then
  if [ -d "$DATA/strata-v0.2.9" ]; then STRATA_DIR=$DATA/strata-v0.2.9; else STRATA_DIR=$MODELS/strata-v0.2.9; fi
fi

printf 'iq3s_test: starting the server on http://%s:%s with %s (the log is %s)\n' "$HOST" "$PORT" "$CFG" "$LOG"
nohup bash run.sh "$DATA" --port "$PORT" --host "$HOST" --config "$CFG" --strata "$STRATA_DIR" >>"$LOG" 2>&1 &
echo $! >"$PIDFILE"
SPID=$(cat "$PIDFILE")

for ((i = 0; i < WAIT; i++)); do
  health && break
  # the server's process gone (or a zombie -- it exited and this shell has not reaped it yet): say so now, with the
  # log's tail, rather than waiting out WAIT for a /health that will never come (M5's dry run, 15 Dec: the engine
  # died loading and 900 s of silence hid the crash in the log)
  if ! kill -0 "$SPID" 2>/dev/null || [ "$(sed 's/.*) //' "/proc/$SPID/stat" 2>/dev/null | cut -d' ' -f1)" = "Z" ]; then
    printf 'error: the server (pid %s) died after %ss; the log is %s, its tail:\n' "$SPID" "$i" "$LOG" >&2
    tail -n 30 "$LOG" >&2
    exit 1
  fi
  sleep 1
done
if ! health; then
  printf 'error: the server did not become ready on port %s in %ss; %s\n' "$PORT" "$WAIT" "tail $LOG" >&2
  exit 1
fi
printf 'iq3s_test: the server is up after %ss\n' "$i"

payload=$(python3 - <<'PY'
import json
print(json.dumps({
    "model": "test",
    "messages": [{"role": "user", "content": "Who is the 1st president of the United States"}],
    "max_tokens": 1024,
    "temperature": 0,
}))
PY
)
response=$(curl -sS --max-time 600 "http://$HOST:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' -d "$payload")
python3 - "$response" <<'PY'
import json, sys
choice = (json.loads(sys.argv[1]).get("choices") or [{}])[0]
text = choice.get("message", {}).get("content") or ""
reason = choice.get("finish_reason")
print("prompt: Who is the 1st president of the United States")
print("answer:", text)
ok = "george washington" in text.lower() and reason == "stop"
print("SMOKE TEST %s (finish_reason=%r)" % ("PASSED" if ok else "FAILED", reason))
sys.exit(0 if ok else 1)
PY