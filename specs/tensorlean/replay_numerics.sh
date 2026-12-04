#!/usr/bin/env bash
set -euo pipefail

# Called inside a bounded cycle by verify.sh --numerics --gpu.
work=$1
for entry in gate verify; do
  ptxas -arch=sm_86 "$work/$entry-whole.ptx" -o "$work/$entry.cubin"
done
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Icrates/ds-cuda/csrc \
  specs/tensorlean/ReplayNumerics.cpp -lcuda -o "$work/replay-numerics"
symbol() {
  awk '/^\.entry / { sub(/\($/, "", $2); print $2 }' "$1"
}
gpu_clients=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
maya_connections=$(ss -Hnt '( sport = :8080 or dport = :8080 )')
if [[ -n $gpu_clients || -n $maya_connections ]]; then
  echo "GPU or Maya is busy. Run the device replay in an idle window." >&2
  exit 1
fi
runner=("$work/replay-numerics" "$work/gate.cubin" "$(symbol "$work/gate-whole.ptx")"
  "$work/verify.cubin" "$(symbol "$work/verify-whole.ptx")")
"${runner[@]}"
model=models/deepseek-4.1-flash-1017
if [[ $(basename "$(readlink -f "$model")") == Mix-128G ]]; then
  python3 specs/tensorlean/mix_witness.py "$work"
  "${runner[@]}" "$work" "$(< "$work/mix-bits")"
else
  echo "Mix-128G checkpoint witness not measured (Mix-128G is not selected)."
fi
