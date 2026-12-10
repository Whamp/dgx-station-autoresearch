#!/usr/bin/env bash
# One exclusive GPU session: start ds serve (Maya-S, 256K x 8 slots) on port 18103 under
# Nsight Systems, prime the prefix cache, then trace short windows of C=1/C=4/C=8 agent waves.
# Usage: flock -x /tmp/gargantua-rig.lock evals/agent_coding/runs/2026-12-09-maya-s-decode-breakdown/session-nsys.sh OUTDIR [extra env...]
# TRACE=0 runs the same waves on a plain server (no Nsight Systems) for clean timings.
# WAVES is a space-separated list of label:concurrency:trace_delay_s:trace_len_s entries.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
OUT="$1"; shift || true
mkdir -p "$OUT"
HERE="evals/agent_coding/runs/2026-12-09-maya-s-decode-breakdown"
PORT=18103
SESSION="vx$$"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$OUT/smi-before.csv"
if [ -s "$OUT/smi-before.csv" ]; then echo "GPUs busy:"; cat "$OUT/smi-before.csv"; exit 3; fi
free -g > "$OUT/free-before.txt"
export CUDA_VISIBLE_DEVICES=GPU-b7d91730-fe96-db79-403e-14436f8d5a4e,GPU-6cf42ade-786c-ff00-0b29-9a57c8bea017,GPU-ba35e12d-1d29-2ad5-6c00-c08697b8639d,GPU-4ac7d064-93e5-eca1-73b7-1062935863e8
export CUDA_HOME=/usr
for kv in "$@"; do export "$kv"; done
{ git rev-parse HEAD; echo "binary=${DS_BIN:-./target/release/ds}"; } > "$OUT/revision.txt"
env | grep -E '^DS_' > "$OUT/env.txt" || true
LAUNCH=()
if [ "${TRACE:-1}" = 1 ]; then LAUNCH=(nsys launch --session-new="$SESSION" --trace=cuda --cuda-graph-trace=node); fi
# DS_BIN selects another server binary, for example a saved baseline build.
"${LAUNCH[@]}" "${DS_BIN:-./target/release/ds}" serve --engine rig --port $PORT --max-context 256k --max-num-seqs 8 \
  > "$OUT/server.log" 2>&1 &
LPID=$!
stop_server() {
  local pid
  # The nsys launcher's command line also contains the server command, so match the process name.
  pid=$(for p in $(pgrep -f "ds serve --engine rig --port $PORT"); do [ "$(ps -o comm= -p "$p")" = ds ] && echo "$p"; done | head -1)
  if [ -n "$pid" ]; then kill -INT "$pid"; for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done; kill -0 "$pid" 2>/dev/null && kill -KILL "$pid"; fi
  wait "$LPID" 2>/dev/null
  nsys shutdown --session="$SESSION" >/dev/null 2>&1
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$OUT/smi-after.csv"
}
trap stop_server EXIT
T0=$(date +%s)
for _ in $(seq 1 330); do
  if curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
  kill -0 "$LPID" 2>/dev/null || { echo "server exited during boot"; tail -30 "$OUT/server.log"; exit 4; }
  sleep 1
done
echo "boot_s=$(( $(date +%s) - T0 ))" | tee "$OUT/boot.txt"
curl -sf "http://127.0.0.1:$PORT/health" > "$OUT/health-boot.json" || { echo "no health"; exit 5; }
cycle() { ./scripts/run_test_cycle.sh --command python3 "$HERE/wave.py" --url "http://127.0.0.1:$PORT" --out "$OUT/waves.jsonl" "$@"; }
cycle --c 1 --label prime --prime
# Traced waves: start the wave, open a short nsys window mid-decode, then let the wave finish.
traced() { local label=$1 c=$2 delay=$3 dur=$4
  cycle --c "$c" --label "$label" & local D=$!
  sleep "$delay"
  nsys start --session="$SESSION" --output="$OUT/$label" --force-overwrite=true
  sleep "$dur"
  nsys stop --session="$SESSION"
  wait "$D"
}
server_pid() { for p in $(pgrep -f "ds serve --engine rig --port $PORT"); do [ "$(ps -o comm= -p "$p")" = ds ] && echo "$p"; done | head -1; }
if [ "${SAMPLE:-0}" = 1 ]; then
  # Host memory pressure and thread states, to explain long prefix snapshot saves.
  bash "$HERE/sample_host.sh" "$(server_pid)" "$OUT/host-samples.txt" &
fi
if [ "${TRACE:-1}" = 0 ]; then
  # The engine step trace (SIGUSR1) records per-step host timings without CUDA tracing.
  kill -USR1 "$(server_pid)"; date +%s.%N > "$OUT/trace-start-unix.txt"; sleep 1
  curl -sf "http://127.0.0.1:$PORT/health" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("trace_dir") or "")' > "$OUT/trace_dir.txt"
fi
for w in ${WAVES:-C1:1:0:0 C1:1:0:0 C4:4:0:0 C4:4:0:0 C8:8:0:0 C8:8:0:0}; do
  IFS=: read -r label c delay dur <<< "$w"
  if [ "$dur" != 0 ] && [ "${TRACE:-1}" = 1 ]; then traced "${label}_traced" "$c" "$delay" "$dur"; else cycle --c "$c" --label "$label"; fi
done
if [ "${TRACE:-1}" = 0 ]; then
  kill -USR1 "$(server_pid)"; sleep 2
  TD=$(cat "$OUT/trace_dir.txt"); [ -n "$TD" ] && [ -d "$TD" ] && cp -r "$TD" "$OUT/step-trace"
fi
curl -sf "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics-end.txt"
echo "session_s=$(( $(date +%s) - T0 ))" | tee -a "$OUT/boot.txt"
