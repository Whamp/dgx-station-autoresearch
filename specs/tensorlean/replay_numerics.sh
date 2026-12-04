#!/usr/bin/env bash
set -euo pipefail

# Called inside a bounded cycle by verify.sh --numerics --gpu.
work=$1
for entry in gate paired verify; do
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
replay() {
  for decode in gate paired; do
    "$work/replay-numerics" "$work/$decode.cubin" "$(symbol "$work/$decode-whole.ptx")" \
      "$work/verify.cubin" "$(symbol "$work/verify-whole.ptx")" "$@"
    if [[ ${2:-} == bounded ]]; then
      python3 specs/tensorlean/bounded_replay.py check "$work"
    fi
  done
}
if [[ ${2:-} != bounded ]]; then replay; fi
model=models/deepseek-4.1-flash-1017
if [[ $(basename "$(readlink -f "$model")") == Mix-128G ]]; then
  if [[ ${2:-} == bounded ]]; then
    for sample in dense captured; do
      python3 specs/tensorlean/bounded_replay.py "$sample" "$work"
      replay "$work" bounded
    done
  else
    python3 specs/tensorlean/mix_witness.py "$work"
    replay "$work" "$(< "$work/mix-bits")"
  fi
else
  if [[ ${2:-} == bounded ]]; then echo "Bounded replay requires Mix-128G" >&2; exit 1; fi
  echo "Mix-128G checkpoint witness not measured (Mix-128G is not selected)."
fi
