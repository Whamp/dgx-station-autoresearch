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

if [[ "$*" == --selected-values ]]; then
  exec "$root/scripts/run_test_cycle.sh" --command lake -d "$upstream/lean" env lean -DwarningAsError=true "$root/specs/tensorlean/SelectedValues.lean"
fi
if [[ "$*" == --routed-down ]]; then
  exec "$root/scripts/run_test_cycle.sh" --command lake -d "$upstream/lean" env lean -DwarningAsError=true "$root/specs/tensorlean/RoutedDown.lean"
fi
if [[ "$*" == --head-shards ]]; then
  exec "$root/scripts/run_test_cycle.sh" --command lake -d "$upstream/lean" env lean -DwarningAsError=true "$root/specs/tensorlean/HeadShards.lean"
fi
if [[ "$*" == --peer-rows ]]; then
  exec "$root/scripts/run_test_cycle.sh" --command lake -d "$upstream/lean" env lean -DwarningAsError=true "$root/specs/tensorlean/PeerRows.lean"
fi
if [[ "$*" == --topk ]]; then
  exec "$root/scripts/run_test_cycle.sh" --command lake -d "$upstream/lean" env lean -DwarningAsError=true "$root/specs/tensorlean/StableCompaction.lean"
fi

cycles=()
case "$*" in
  "") ;;
  --whole|--bounds|"--bounds --gpu"|"--bounds --routed"|--numerics|"--numerics --gpu") cycles=("$root/scripts/run_test_cycle.sh" --command) ;;
  *) echo "usage: $0 [--whole | --topk | --peer-rows | --head-shards | --routed-down | --selected-values | --bounds [--gpu | --routed] | --numerics [--gpu]]" >&2; exit 2 ;;
esac
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
cd "$root"
"${cycles[@]}" /usr/bin/nvcc -ptx -arch=compute_86 -O3 --use_fast_math -std=c++20 \
  -Icrates/ds-cuda/csrc crates/ds-cuda/csrc/ds_gguf_gemm.cu -o "$work/native.ptx"
python3 specs/tensorlean/extract.py "$work/native.ptx" "$work"
if [[ -n ${1:-} ]]; then
  cp specs/tensorlean/{WholeKernel,WholeProofs}.lean "$work/"
  cd "$upstream/lean"
  project_path=$(lake env printenv LEAN_PATH)
  export LEAN_PATH="$work:$project_path"
  "${cycles[@]}" lean --root="$work" -DwarningAsError=true -o "$work/WholeKernel.olean" "$work/WholeKernel.lean"
  if [[ $1 == --bounds ]]; then
    for module in BoundedDot IQ1Scales IQ1Row BoundedSwiGLU CompiledDots; do
      cp "$root/specs/tensorlean/$module.lean" "$work/"
      "${cycles[@]}" lean --root="$work" -DwarningAsError=true -o "$work/$module.olean" "$work/$module.lean"
    done
    "${cycles[@]}" lean -DwarningAsError=true "$work/WholeProofs.lean"
    if [[ ${2:-} == --gpu ]]; then
      "${cycles[@]}" bash "$root/specs/tensorlean/replay_numerics.sh" "$work" bounded
    elif [[ ${2:-} == --routed ]]; then
      "${cycles[@]}" bash "$root/specs/tensorlean/routed/replay.sh" "$work"
    fi
    (cd "$work" && sha256sum gate-whole.ptx paired-whole.ptx verify-whole.ptx)
    exit
  fi
  if [[ $1 == --numerics ]]; then
    cp "$root"/specs/tensorlean/{NumericalWitness,WitnessProofs}.lean "$work/"
    "${cycles[@]}" lean --root="$work" -DwarningAsError=true -o "$work/NumericalWitness.olean" "$work/NumericalWitness.lean"
    "${cycles[@]}" lean -DwarningAsError=true "$work/WitnessProofs.lean"
    if [[ ${2:-} == --gpu ]]; then
      "${cycles[@]}" bash "$root/specs/tensorlean/replay_numerics.sh" "$work"
    fi
    (cd "$work" && sha256sum gate-whole.ptx paired-whole.ptx verify-whole.ptx)
    exit
  fi
  "${cycles[@]}" lean -DwarningAsError=true "$work/WholeProofs.lean"
  run=(lean -DwarningAsError=true --run "$work/WholeKernel.lean")
  "${cycles[@]}" "${run[@]}" "$work/gate-whole.ptx" 5120 1 resident all
  "${cycles[@]}" "${run[@]}" "$work/paired-whole.ptx" 5120 1 resident all
  "${cycles[@]}" "${run[@]}" "$work/gate-whole.ptx" 256 1 mapped all
  "${cycles[@]}" "${run[@]}" "$work/verify-whole.ptx" 256 1 resident all
  "${cycles[@]}" "${run[@]}" "$work/verify-whole.ptx" 256 5 resident all
  "${cycles[@]}" "${run[@]}" "$work/verify-whole.ptx" 256 6 mapped all clamp
  # Run each warp of the 5120-wide grouped CTA separately inside one cycle.
  # Each invocation starts with fresh memory and checks its own output cells.
  printf '%s\n' 0 1 2 3 > "$work/warps"
  "${cycles[@]}" xargs -a "$work/warps" -n 1 -P 4 "${run[@]}" "$work/verify-whole.ptx" 5120 6 resident
  (cd "$work" && sha256sum gate-whole.ptx paired-whole.ptx verify-whole.ptx)
  exit
fi

cp specs/tensorlean/Check.lean "$work/"
cd "$upstream/lean"
lake env lean -DwarningAsError=true "$work/Check.lean"
cd "$work"
sha256sum gate.ptx iq1code.ptx iq1dot.ptx iq1-table.txt verify.ptx reduce.ptx
echo "TensorLean accepted all five contracts and all five mutation checks."
