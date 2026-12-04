#!/usr/bin/env bash
set -euo pipefail

root=$(git rev-parse --show-toplevel)
upstream=$(realpath "${TENSORLEAN_ROOT:?Set TENSORLEAN_ROOT to the prepared TensorLean checkout}")
revision=84150a0d0a1e95e6b8c41c82310a048af23abf0a
if [[ $(git -C "$upstream" rev-parse HEAD) != "$revision" ]] ||
    ! git -C "$upstream" diff --quiet HEAD -- lean; then
  echo "Expected unmodified TensorLean sources at $revision" >&2
  exit 1
fi

work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
cd "$root"
/usr/bin/nvcc -ptx -arch=compute_86 -O3 --use_fast_math -std=c++20 \
  -Icrates/ds-cuda/csrc crates/ds-cuda/csrc/ds_gguf_gemm.cu -o "$work/native.ptx"
python3 specs/tensorlean/extract.py "$work/native.ptx" "$work"
cp specs/tensorlean/Check.lean "$work/"
cd "$upstream/lean"
lake env lean -DwarningAsError=true "$work/Check.lean"
cd "$work"
sha256sum gate.ptx iq1code.ptx iq1dot.ptx iq1-table.txt verify.ptx reduce.ptx
echo "TensorLean accepted all five contracts and all five mutation checks."
