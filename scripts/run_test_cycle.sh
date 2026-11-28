#!/usr/bin/env bash
set -euo pipefail

# Hard 5-minute (300s) wall-clock cap per test & benchmark cycle.
export MAX_CYCLE_SECONDS="${MAX_CYCLE_SECONDS:-300}"
export MODE="${1:-probe}"

export CUDA_VISIBLE_DEVICES="GPU-266a22fe-380a-3200-afa4-40faf996ff4a"
export CUDA_DEVICE_MODALITY="ATS"
export CUDA_HOME="/usr/local/cuda"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
mkdir -p results

# Run external API/agent benchmarks through the same hard wall-clock guard.
# The command owns its structured receipts, just as ds-bench does below.
if [[ "${1:-}" == "--command" ]]; then
  shift
  exec timeout --signal=TERM --kill-after=5 295 "$@"
fi

echo "=== deepseek-scratch test cycle (cap=${MAX_CYCLE_SECONDS}s, mode=${MODE}) ==="
export START_TS="$(date +%s)"

timeout --signal=TERM --kill-after=10 "${MAX_CYCLE_SECONDS}" bash -c '
  set -euo pipefail
  echo "[1/3] Building release workspace (Rust 1.100.0 + neoverse-v2 + CUDA 13.2 sm_103a)..."
  cargo build --release --workspace

  echo "[2/3] Running workspace unit + GB300 SM103 GPU tests..."
  cargo test --release --workspace -- --nocapture

  REMAINING=$(( MAX_CYCLE_SECONDS - ( $(date +%s) - START_TS ) ))
  if [ "$REMAINING" -lt 15 ]; then
    echo "Remaining budget (${REMAINING}s) too small for benchmark sweep; stopping within 5m cap."
    exit 0
  fi

  echo "[3/3] Running ds-bench (remaining budget=${REMAINING}s, mode=${MODE})..."
  ./target/release/ds-bench --mode "${MODE}" --max-seconds "${REMAINING}" --results-dir results
'
