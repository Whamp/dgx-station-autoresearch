#!/usr/bin/env bash
# Isolated VRAM expert kernel probe: timing, then single-launch Nsight Compute profiles of the
# Maya-S decode w13 (gate/up) and w2 (down) kernels at 1 and 2 rows.
# Usage: flock -x /tmp/gargantua-rig.lock evals/agent_coding/runs/2026-12-09-maya-s-decode-breakdown/session-kernels.sh OUTDIR TESTBIN
set -uo pipefail
OUT="$1"; BIN="$2"
mkdir -p "$OUT"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$OUT/smi-before.csv"
if [ -s "$OUT/smi-before.csv" ]; then echo "GPUs busy:"; cat "$OUT/smi-before.csv"; exit 3; fi
export CUDA_VISIBLE_DEVICES=GPU-b7d91730-fe96-db79-403e-14436f8d5a4e,GPU-6cf42ade-786c-ff00-0b29-9a57c8bea017,GPU-ba35e12d-1d29-2ad5-6c00-c08697b8639d,GPU-4ac7d064-93e5-eca1-73b7-1062935863e8
export CUDA_HOME=/usr
PROBE=(tests::gguf_iq_decode_vram_expert_probe --ignored --exact --nocapture --test-threads 1)
DENSE=(tests::gguf_q8_0_decode_dense_probe --ignored --exact --nocapture --test-threads 1)
DS_PROBE_ROWS=1,2,3,4,6 timeout 120 "$BIN" "${PROBE[@]}" 2>&1 | grep -E "VRAM_EXPERT_PROBE|test result|panicked" | tee "$OUT/probe.txt"
DS_PROBE_ROWS=1,2 timeout 120 "$BIN" "${DENSE[@]}" 2>&1 | grep -E "DENSE_Q8_PROBE|test result|panicked" | tee -a "$OUT/probe.txt"
# Dense Q8_0 M=1 GEMV: the first shape is attn_q_b (64 timed + 4 warm launches), then attn_output_b.
for spec in q_b:3 o_b:67; do
  DS_PROBE_ROWS=1 timeout 240 ncu --set full --import-source yes -k regex:gguf_q8_0_m1_kernel --launch-skip "${spec#*:}" --launch-count 1 \
    -f -o "$OUT/ncu-q8_0_m1-${spec%%:*}" "$BIN" "${DENSE[@]}" > "$OUT/ncu-q8_0_m1-${spec%%:*}.log" 2>&1
  echo "ncu q8_0_m1 ${spec%%:*} exit=$?"
done
# Per call the launches are w13<cold=1>, w2<cold=1>, w13<cold=2>, w2<cold=2>; skip 6 matching
# launches so the profiled one is the VRAM pass of the fourth call.
for m in 1 2; do
  for k in gguf_moe_w13_iq1_2row_kernel gguf_moe_w2_decode_iq_2row_kernel; do
    DS_PROBE_ROWS=$m timeout 240 ncu --set full --import-source yes -k "regex:$k" --launch-skip 6 --launch-count 1 \
      -f -o "$OUT/ncu-$k-m$m" "$BIN" "${PROBE[@]}" > "$OUT/ncu-$k-m$m.log" 2>&1
    echo "ncu $k m=$m exit=$?"
  done
done
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$OUT/smi-after.csv"
