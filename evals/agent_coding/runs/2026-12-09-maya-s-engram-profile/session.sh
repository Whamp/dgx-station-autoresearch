#!/usr/bin/env bash
# usage: flock -x /tmp/gargantua-rig.lock session.sh <label> <drop|keep> <phases...>
# Boots one rig server on port 18106, runs each phase through run_test_cycle.sh --command,
# stops the server. ENV_EXTRA (space-separated VAR=value) adds server environment.
set -uo pipefail
WT="$(cd "$(dirname "$0")/../../../.." && pwd)"
label=$1; cache=$2; shift 2
OUT=/home/will/tmp/engram-prof/$label
mkdir -p "$OUT"
cd "$WT"
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>200' | wc -l)
if [[ $busy != 0 ]]; then echo "GPUS_BUSY"; nvidia-smi; exit 3; fi
if ss -ltn | grep -q ':18106 '; then echo "PORT_BUSY"; exit 3; fi
if [[ -d cache/prefix-snapshots ]]; then rm -r -- cache/prefix-snapshots; fi
if [[ $cache == drop ]]; then sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; echo "dropped page cache $(date +%T)"; fi
( while :; do echo "$(date +%s.%N) $(cat /sys/block/nvme1n1/stat) $(awk '/^Cached:/{print $2}' /proc/meminfo)"; sleep 0.1; done ) > "$OUT/nvme.log" &
SAMPLER=$!
export CUDA_VISIBLE_DEVICES="GPU-b7d91730-fe96-db79-403e-14436f8d5a4e,GPU-6cf42ade-786c-ff00-0b29-9a57c8bea017,GPU-ba35e12d-1d29-2ad5-6c00-c08697b8639d,GPU-4ac7d064-93e5-eca1-73b7-1062935863e8"
export CUDA_HOME=/usr
BIN=${BIN:-./target/release/ds}
cp -- "$BIN" "$OUT/ds.bin"
env ${ENV_EXTRA:-} DS_DRAFTER=dspark "$OUT/ds.bin" serve --engine rig --max-num-seqs 8 --max-context 256k --port 18106 > "$OUT/server.log" 2>&1 &
PID=$!
ok=0; t0=$SECONDS
while (( SECONDS - t0 < 480 )); do
  sleep 3
  if ! kill -0 $PID 2>/dev/null; then echo "server exited during boot"; tail -30 "$OUT/server.log"; break; fi
  if curl -s -m 3 http://127.0.0.1:18106/health | grep -q '"status":"ok"'; then ok=1; break; fi
done
echo "boot_s=$((SECONDS - t0)) ok=$ok $(date +%T)"
if [[ $ok == 1 ]]; then
  sleep 20   # let idle warmup tasks finish before measuring
  for ph in "$@"; do
    echo "-- $ph $(date +%T) MemAvailable=$(awk '/MemAvailable/ {printf "%.1f GiB", $2/1048576}' /proc/meminfo)"
    ./scripts/run_test_cycle.sh --command python3 -I /home/will/tmp/engram-prof/drive.py \
      --phase "${ph%%:*}" --label "$label-$ph" --log "$OUT/server.log" --out "$OUT/drive.jsonl" 2>&1 \
      | grep -E '^\{|Failure|timed out|Traceback|Error' | cut -c1-600
  done
fi
git checkout -- results/latest.md 2>/dev/null
if kill -0 $PID 2>/dev/null; then
  kill -INT $PID
  for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done
  if kill -0 $PID 2>/dev/null; then echo "server alive after SIGINT; TERM"; kill -TERM $PID; sleep 5; fi
  if kill -0 $PID 2>/dev/null; then kill -KILL $PID; fi
fi
wait $PID 2>/dev/null
kill $SAMPLER 2>/dev/null
echo "stopped $(date +%T)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
