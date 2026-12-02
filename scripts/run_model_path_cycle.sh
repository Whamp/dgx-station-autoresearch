#!/usr/bin/env bash
# Focused CPU/mock cycle for the fixed Project Maya GGUF path.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ "${1:-}" != "--bounded" || -z "${CYCLE_STAMP:-}" ]]; then
  exec ./scripts/run_test_cycle.sh --command bash scripts/run_model_path_cycle.sh --bounded
fi

mkdir -p results
stamp="$CYCLE_STAMP"
model_link="models/deepseek-4.1-flash-1017"
model_snapshot="$(basename "$(readlink "$model_link" || true)")"
git_sha="$(git rev-parse HEAD)"
started=$SECONDS
build=not_run
tests=not_run
smoke=not_run
layout=not_run
ignore=not_run
log="results/model-path-${stamp}.log"

finish() {
  local rc=$?
  trap - EXIT TERM
  jq -n --arg timestamp "$stamp" --argjson elapsed "$((SECONDS - started))" \
    --argjson exit_code "$rc" --arg build "$build" --arg tests "$tests" \
    --arg smoke "$smoke" --arg layout "$layout" --arg ignore "$ignore" --arg log "$log" \
    --argjson hardware "$CYCLE_HARDWARE_JSON" --argjson maya "$CYCLE_MAYA_PROCESSES_JSON" \
    --arg git_sha "$git_sha" --arg model_link "$model_link" --arg model_snapshot "$model_snapshot" \
    '{schema_version:3, timestamp:$timestamp, scope:"fixed-model-path", mode:"cpu/mock",
      engine_mode:"mock", is_real_model:false, elapsed_seconds:$elapsed,
      deadline_seconds:(env.MAX_CYCLE_SECONDS | tonumber), timed_out:($exit_code == 124),
      revision:{git_sha:$git_sha, model_symlink:$model_link, model_snapshot:$model_snapshot},
      exit_code:$exit_code, build:$build, unit_and_cli_tests:$tests, real_tokenizer_mock_smoke:$smoke,
      gguf_layout:$layout, git_ignore:$ignore, cuda_kernel_tests:"not run: path-only change",
      single_stream_tps:"not measured: mock results are not inference performance",
      concurrent_tps:"not measured: path-only change",
      kernel_vram_pcie:"not measured: path-only change", hardware:$hardware,
      service_state:{project_maya_processes:$maya, live_services_modified:false},
      validation:{quality:"not validated", full_context:"not validated", kv_capacity:"not measured"},
      log:$log}' \
    | tee "results/cycle-${stamp}.json"
  {
    printf '# Model path cycle — %s\n\n' "$stamp"
    printf -- '- Exit: %s; elapsed: %ss (300s hard outer cap)\n' "$rc" "$((SECONDS - started))"
    printf -- '- Build: %s; CPU/mock tests: %s; real-tokenizer mock smoke: %s; GGUF layout: %s; Git ignore: %s\n' "$build" "$tests" "$smoke" "$layout" "$ignore"
    printf -- '- GPU kernel tests not run. TTFT/ITL/TPS, concurrency, VRAM/PCIe benchmarks not measured.\n'
    printf -- '- No GPU allocations or live-service changes.\n- Receipts: results/cycle-%s.json; %s\n\n' "$stamp" "$log"
    printf 'Project Maya processes: %s\n\n' "$CYCLE_MAYA_PROCESSES_JSON"
    printf 'Passive GPU snapshot (GiB):\n\n```json\n%s\n```\n' "$CYCLE_HARDWARE_JSON"
  } > results/latest.md
  exit "$rc"
}
trap finish EXIT
trap 'exit 124' TERM

layout=failed
if [[ ! -L "$model_link" || ! -d "$model_link" ]]; then
  echo "ERROR: $model_link must be a symlink to a Project Maya checkpoint directory" >&2
  exit 1
fi
if [[ ! -r "$model_link/maya-ds4/tensors.txt" &&
      -z "$(find -L "$model_link" -maxdepth 1 -type f -name '*.gguf' -print -quit)" ]]; then
  echo "ERROR: no Maya companion-pack manifest or GGUF shard found through $model_link" >&2
  exit 1
fi
layout=passed

build=failed
cargo build --release --workspace 2>&1 | tee "$log"
build=passed
tests=failed
cargo test --release -p ds-config -p ds-weights -p ds-cli -p ds-server -- --skip rig_ 2>&1 | tee -a "$log"
tests=passed
smoke=failed
./target/release/ds query --local --engine mock "Hello" 2>&1 | tee -a "$log"
smoke=passed
ignore=failed
# Git cannot inspect a path beyond a directory symlink; check the ignored link itself.
if [[ -L models ]]; then
  git check-ignore models | tee -a "$log"
else
  git check-ignore "$model_link" | tee -a "$log"
fi
git diff --check
ignore=passed
