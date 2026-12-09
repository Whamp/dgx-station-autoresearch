#!/usr/bin/env bash
# Run under: flock -x /tmp/gargantua-rig.lock ear.sh <scope>
# Exact reference (DS_GGUF_EXACT_REF=1) writes logits and the router trace; the baseline and
# the wkv candidate are scored against it with fixed and free routers. All five domains per run.
set -uo pipefail
scope=${1:-prefill}
WT="$(cd "$(dirname "$0")/../../../.." && pwd)"
D=/home/will/tmp/engram-prof
O=$D/ear-$scope; mkdir -p "$O"
cd "$WT"
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>200' | wc -l)
if [[ $busy != 0 ]]; then echo "GPUS_BUSY"; exit 3; fi
export CUDA_VISIBLE_DEVICES="GPU-b7d91730-fe96-db79-403e-14436f8d5a4e,GPU-6cf42ade-786c-ff00-0b29-9a57c8bea017,GPU-ba35e12d-1d29-2ad5-6c00-c08697b8639d,GPU-4ac7d064-93e5-eca1-73b7-1062935863e8"
export CUDA_HOME=/usr DS_DRAFTER=none
echo "ref $(date +%T)"
DS_GGUF_EXACT_REF=1 ./scripts/run_test_cycle.sh --command "$D/ds-bench-base" --mode rig --ear10 "$scope" \
  --ear10-write-native-logits "$O/ref.bin" --ear10-fixed-router "$O/router.bin" > "$O/ref.log" 2>&1
echo "ref exit=$? $(date +%T)"; grep -v ' DEBUG ' "$O/ref.log" | tail -5
for cand in base wkv; do
  echo "$cand $(date +%T)"
  ./scripts/run_test_cycle.sh --command "$D/ds-bench-$cand" --mode rig --ear10 "$scope" \
    --ear10-read-native-logits "$O/ref.bin" --ear10-fixed-router "$O/router.bin" --ear10-free-router > "$O/$cand.log" 2>&1
  echo "$cand exit=$? $(date +%T)"; grep -v ' DEBUG ' "$O/$cand.log" | tail -25
done
git checkout -- results/latest.md 2>/dev/null
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
