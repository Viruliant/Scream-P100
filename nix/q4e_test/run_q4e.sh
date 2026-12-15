#!/usr/bin/env bash
# nix/q4e_test/run_q4e.sh [DATA] [--port N] [--config FILE]: start q4e's server and ask it the smoke
# question, the way nix/new_tests/run_Qwen4_35b.sh does on the example branch.
#
# DATA is the directory get_qwen4_35b.sh prepared (profile.json in it, the models under
# /home/5dd578ff/shared/models). The server runs in the background, its log in DATA/logs/q4e_test.log
# and its pid in DATA/q4e_test.pid; nix/q4e_test/end_service.sh stops it. The engine loads in about
# five minutes, so the script waits up to STRATA_WAIT seconds (900 by default) for /health.
#
#   nix develop --command ./nix/q4e_test/run_q4e.sh
#   nix develop --command ./nix/q4e_test/run_q4e.sh --config /home/5dd578ff/shared/models/qwen4-35b/profile-one.json
#   PORT=8081 nix develop --command ./nix/q4e_test/run_q4e.sh
#
# The smoke question is the one nix/new_tests uses: "Who is the 1st president of the United States",
# greedy, and the answer must contain "george washington" with finish_reason "stop".
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)

DATA=${SCREAM_Q4E_DATA:-${SCREAM_MODELS:-/home/5dd578ff/shared/models}/qwen4-35b}
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}
CFG=
WAIT=${STRATA_WAIT:-900}

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT=${2:?--port N}; shift 2 ;;
    --host) HOST=${2:?--host ADDRESS}; shift 2 ;;
    --config) CFG=${2:?--config FILE}; shift 2 ;;
    -h | --help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) [ "${1#-}" = "$1" ] || { printf 'error: unknown option %s\n' "$1" >&2; exit 1; }
       DATA=$1; shift ;;
  esac
done

cd "$ROOT"
[ -f "$DATA/profile.json" ] || {
  printf 'error: no %s/profile.json; run ./nix/q4e_test/get_qwen4_35b.sh %s first.\n' "$DATA" "$DATA" >&2
  exit 1; }
[ -n "$CFG" ] || CFG=$DATA/profile.json
[ -f "$CFG" ] || { printf 'error: no %s\n' "$CFG" >&2; exit 1; }

mkdir -p "$DATA/logs"
LOG=$DATA/logs/q4e_test.log
PIDFILE=$DATA/q4e_test.pid

health() { curl -fsS --max-time 3 "http://$HOST:$PORT/health" >/dev/null 2>&1; }

if health; then
  printf 'q4e_test: something is already serving on %s:%s; %s to stop it first.\n' "$HOST" "$PORT" "$HERE/end_service.sh" >&2
  exit 1
fi

printf 'q4e_test: starting the server on http://%s:%s with %s (the log is %s)\n' "$HOST" "$PORT" "$CFG" "$LOG"
nohup bash run.sh "$DATA" --port "$PORT" --host "$HOST" --config "$CFG" >>"$LOG" 2>&1 &
echo $! >"$PIDFILE"

for ((i = 0; i < WAIT; i++)); do
  health && break
  sleep 1
done
if ! health; then
  printf 'error: the server did not become ready on port %s in %ss; %s\n' "$PORT" "$WAIT" "tail $LOG" >&2
  exit 1
fi
printf 'q4e_test: the server is up after %ss\n' "$i"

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
