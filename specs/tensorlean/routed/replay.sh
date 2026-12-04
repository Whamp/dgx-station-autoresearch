#!/usr/bin/env bash
# verify.sh runs this replay in a bounded cycle from the repository root.
set -euo pipefail
work=$1
src=specs/tensorlean/routed
model=models/deepseek-4.1-flash-1017
[[ -L $model && $(basename "$(realpath "$model")") == Mix-128G ]]
unzip -q specs/tensorlean/fixtures/routed-mix-128g.zip -d "$work/decode"
g++ -O3 -std=c++20 -Wall -Wextra -Werror "$src/AuditRouted.cpp" -o "$work/audit"
g++ -O3 -std=c++20 -Wall -Wextra -Werror -Icrates/ds-cuda/csrc "$src/ReplayRouted.cpp" -lcuda -o "$work/grouped"
ptxas -arch=sm_86 "$work/verify-whole.ptx" -o "$work/grouped.cubin"
ptxas -arch=sm_86 "$work/paired-whole.ptx" -o "$work/paired.cubin"
ptxas -arch=sm_86 "$work/gate-whole.ptx" -o "$work/gate.cubin"
entry=$(awk '/^\.entry / { sub(/\($/, "", $2); print $2 }' "$work/verify-whole.ptx")
clients=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
traffic=$(ss -Hnt '( sport = :8080 or dport = :8080 )')
if [[ -n $clients || -n $traffic ]]; then
  echo "GPU or Maya is busy. The routed replay requires an idle window." >&2
  exit 1
fi
gate=$(awk '/^\.entry / { sub(/\($/, "", $2); print $2 }' "$work/gate-whole.ptx")
paired=$(awk '/^\.entry / { sub(/\($/, "", $2); print $2 }' "$work/paired-whole.ptx")
for layout in resident mixed; do
  "$work/grouped" "$work/decode" "$work/paired-$layout" "$work/grouped.cubin" "$entry" "$work/paired.cubin" "$paired" "$layout"
  "$work/grouped" "$work/decode" "$work/$layout" "$work/grouped.cubin" "$entry" "$work/gate.cubin" "$gate" "$layout"
done
for prompt in 1 2 3 4 5 6; do
  "$work/audit" "$work/decode" "$work/iq1-table.txt" "$prompt"
  for layout in resident mixed; do
    "$work/audit" "$work/$layout" "$work/iq1-table.txt" "$prompt" "$work/decode"
  done
done
awk -F '\t' '$1 != "prompt" { n += $5; covered += $17; if ($10 > e) e=$10 }
  END { printf "%d checked, %d inside wide bound, max absolute error %.12g\n", n, covered, e }' \
  "$work"/{decode,resident,mixed}/audit-*.tsv
