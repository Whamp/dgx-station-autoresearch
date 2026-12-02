#!/usr/bin/env bash
set -euo pipefail

# Hard 5-minute (300s) wall-clock cap per test & benchmark cycle.
# Strict 1..3-digit base-10 regex prevents leading-zero octal and 64-bit overflow bypasses.
RAW_CAP="${MAX_CYCLE_SECONDS:-300}"
if ! [[ "$RAW_CAP" =~ ^[1-9][0-9]{0,2}$ ]] || (( RAW_CAP > 300 )); then
  echo "ERROR: MAX_CYCLE_SECONDS must be a decimal integer in 1..=300 (got: ${RAW_CAP})" >&2
  exit 2
fi
export MAX_CYCLE_SECONDS="$RAW_CAP"

# The device order is part of the server60 hardware contract.
RIG_GPU_UUIDS=(
  GPU-b7d91730-fe96-db79-403e-14436f8d5a4e
  GPU-6cf42ade-786c-ff00-0b29-9a57c8bea017
  GPU-ba35e12d-1d29-2ad5-6c00-c08697b8639d
  GPU-4ac7d064-93e5-eca1-73b7-1062935863e8
)
CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${RIG_GPU_UUIDS[*]}")"
export CUDA_VISIBLE_DEVICES
export CUDA_HOME="/usr"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
mkdir -p results

START_TS="$(date +%s)"
CYCLE_STAMP="$(date +%Y%m%d-%H%M%S)"
CYCLE_JSON="results/cycle-${CYCLE_STAMP}.json"
LATEST_MD="results/latest.md"

# Budget kill-after + bounded fallback receipt publication inside MAX_CYCLE_SECONDS.
if (( MAX_CYCLE_SECONDS >= 20 )); then
  KILL_AFTER=5
  INNER_CAP=$(( MAX_CYCLE_SECONDS - 15 ))
elif (( MAX_CYCLE_SECONDS >= 5 )); then
  KILL_AFTER=1
  INNER_CAP=$(( MAX_CYCLE_SECONDS - 2 ))
else
  KILL_AFTER=0.1
  INNER_CAP=$(( MAX_CYCLE_SECONDS - 1 ))
fi

remaining_secs() {
  local now elapsed rem
  now="$(date +%s)"
  elapsed=$(( now - START_TS ))
  rem=$(( INNER_CAP - elapsed ))
  if (( rem < 0 )); then
    rem=0
  fi
  echo "$rem"
}

is_timeout_rc() {
  local rc="$1"
  local rem
  rem="$(remaining_secs)"
  if (( rc == 124 )); then
    return 0
  fi
  # Forced SIGKILL (137) or SIGTERM (143) when budget is exhausted counts as timeout.
  if (( (rc == 137 || rc == 143) && rem <= 0 )); then
    return 0
  fi
  return 1
}

observe_server60() {
  local smi_raw processes
  CYCLE_HARDWARE_JSON='{"gpus":[],"aggregate_vram_gib":null,"gpu_state_source":"not measured"}'
  CYCLE_MAYA_PROCESSES_JSON=null
  if (( $(remaining_secs) < 3 )); then
    return
  fi
  if processes="$(timeout --kill-after=0.1 1 ps -eo comm=)"; then
    CYCLE_MAYA_PROCESSES_JSON="$(jq -Rnc '
      [inputs | gsub("^\\s+|\\s+$"; "") |
       select(test("^(project-maya|maya-ds4|maya|maya-ik2|maya\\.py|maya-switch)$"))] | unique
    ' <<< "$processes")"
  fi
  if smi_raw="$(timeout --kill-after=0.1 1 nvidia-smi --id="$CUDA_VISIBLE_DEVICES" \
    --query-gpu=uuid,memory.free,memory.used,memory.total \
    --format=csv,noheader,nounits 2>/dev/null)"; then
    CYCLE_HARDWARE_JSON="$(jq -Rn --arg uuids "$CUDA_VISIBLE_DEVICES" '
      [inputs | split(",") | map(gsub("^\\s+|\\s+$"; "")) |
       select(length == 4 and (.[1:] | all(test("^[0-9]+$")))) |
       {uuid: .[0], free_gib: (.[1] | tonumber / 1024),
        used_gib: (.[2] | tonumber / 1024), total_gib: (.[3] | tonumber / 1024)}] as $rows |
      ($uuids | split(",")) as $expected |
      [$expected[] as $uuid | $rows[] | select(.uuid == $uuid)] as $gpus |
      if ($gpus | map(.uuid)) == $expected then
        {gpus: $gpus, aggregate_vram_gib: {
          free: ($gpus | map(.free_gib) | add),
          used: ($gpus | map(.used_gib) | add),
          total: ($gpus | map(.total_gib) | add)
        }, gpu_state_source: "nvidia-smi (passive)"}
      else
        {gpus: $gpus, aggregate_vram_gib: null, gpu_state_source: "incomplete nvidia-smi output"}
      end
    ' <<< "$smi_raw")"
  fi
}
observe_server60
export CYCLE_HARDWARE_JSON CYCLE_MAYA_PROCESSES_JSON CYCLE_STAMP

write_hardware_summary() {
  jq -r --argjson maya "$CYCLE_MAYA_PROCESSES_JSON" '
    "- **RTX 3090 VRAM** (\(.gpu_state_source))",
    (if .aggregate_vram_gib then
      (.aggregate_vram_gib | "  - Aggregate GiB: \(.free) free / \(.used) used / \(.total) total")
    else "  - Aggregate GiB: unavailable" end),
    (.gpus[] | "  - \(.uuid): \(.free_gib) free / \(.used_gib) used / \(.total_gib) total GiB"),
    "- **Project Maya processes**: \(if $maya == null then "unknown"
      elif ($maya | length) == 0 then "none observed" else ($maya | join(", ")) end)"
  ' <<< "$CYCLE_HARDWARE_JSON"
}

emit_fallback_receipt() {
  local mode_label="$1"
  local engine_mode="$2"
  local exit_code="$3"
  local timed_out="$4"
  local failure_msg="$5"
  local build_st="$6"
  local unit_st="$7"
  local cuda_st="$8"
  local cuda_detail="$9"
  local bench_st="${10}"
  local workload_name="${11}"

  local now_ts elapsed_s git_sha git_short git_dirty_bool model_snap
  git_sha=""
  git_short=""
  git_dirty_bool="null"
  model_snap=""
  if [[ -L "models/deepseek-4.1-flash-1017" ]]; then
    model_snap="$(basename "$(readlink models/deepseek-4.1-flash-1017)")"
  fi

  if (( MAX_CYCLE_SECONDS - ( $(date +%s) - START_TS ) >= 3 )); then
    local git_status
    git_sha="$(timeout --kill-after=0.1 1 git rev-parse HEAD 2>/dev/null || true)"
    git_short="${git_sha:0:12}"
    if git_status="$(timeout --kill-after=0.1 1 git status --porcelain 2>/dev/null)"; then
      git_dirty_bool=false
      if [[ -n "$git_status" ]]; then
        git_dirty_bool=true
      fi
    fi
  fi

  # Capture elapsed immediately before receipt publication so probe time is included.
  now_ts="$(date +%s)"
  elapsed_s=$(( now_ts - START_TS ))

  local tmp_json="results/.cycle-${CYCLE_STAMP}.json.tmp.$$"
  local tmp_md="results/.latest.md.tmp.$$"

  jq -n \
    --arg timestamp "$CYCLE_STAMP" \
    --argjson timestamp_unix "$now_ts" \
    --arg mode "$mode_label" \
    --arg engine_mode "$engine_mode" \
    --argjson deadline_seconds "$MAX_CYCLE_SECONDS" \
    --argjson elapsed_seconds "$elapsed_s" \
    --argjson timed_out "$timed_out" \
    --argjson exit_code "$exit_code" \
    --arg failure "$failure_msg" \
    --argjson hardware "$CYCLE_HARDWARE_JSON" \
    --argjson maya "$CYCLE_MAYA_PROCESSES_JSON" \
    --arg git_sha "$git_sha" \
    --arg git_short "$git_short" \
    --argjson git_dirty "$git_dirty_bool" \
    --arg model_snap "$model_snap" \
    --arg build_st "$build_st" \
    --arg unit_st "$unit_st" \
    --arg cuda_st "$cuda_st" \
    --arg cuda_detail "$cuda_detail" \
    --arg bench_st "$bench_st" \
    --arg workload_name "$workload_name" \
    '{
      schema_version: 3,
      timestamp: $timestamp,
      timestamp_unix: $timestamp_unix,
      mode: $mode,
      engine_mode: $engine_mode,
      is_real_model: false,
      deadline_seconds: $deadline_seconds,
      elapsed_seconds: $elapsed_seconds,
      benchmark_elapsed_seconds: null,
      timed_out: $timed_out,
      exit_code: $exit_code,
      failure: (if ($failure | length) > 0 then $failure else null end),
      context_length: "NOT VALIDATED",
      kv_capacity: "NOT MEASURED",
      kv_precision: "NOT VALIDATED",
      revision: {
        git_sha: (if ($git_sha | length) > 0 then $git_sha else null end),
        git_short_sha: (if ($git_short | length) > 0 then $git_short else null end),
        git_dirty: $git_dirty,
        model_symlink: "models/deepseek-4.1-flash-1017",
        model_snapshot: (if ($model_snap | length) > 0 then $model_snap else null end)
      },
      stages: {
        build: { status: $build_st, detail: null },
        unit_tests: { status: $unit_st, detail: null },
        cuda_kernels: { status: $cuda_st, detail: (if ($cuda_detail | length) > 0 then $cuda_detail else null end) },
        benchmark: { status: $bench_st, detail: (if ($failure | length) > 0 then $failure else null end) }
      },
      workload: {
        name: $workload_name,
        requested_concurrencies: [],
        tested_concurrencies: [],
        max_output_tokens: null,
        temperature: null,
        top_p: null,
        reasoning_effort: null,
        shared_prefix_enabled: null,
        cache_state: "not_measured",
        stream: null,
        target_url: null
      },
      hardware: $hardware,
      service_state: {
        project_maya_processes: $maya,
        live_services_modified: false,
        note: "The runner passively reads process names and GPU memory."
      },
      validation: {
        native_precision: "NOT VALIDATED",
        native_precision_detail: "No real model execution completed in this cycle.",
        full_context: "NOT VALIDATED",
        native_context_length: null,
        tested_context_lengths: [],
        quality: "NOT VALIDATED",
        quality_detail: "No real model output quality validation completed in this cycle.",
        kv_capacity: {
          status: "NOT MEASURED",
          reserved_kv_bytes: null,
          usable_kv_tokens: null,
          prefix_cache_allowance: null,
          runtime_safety_headroom_bytes: null,
          note: "KV budget and token capacity not measured in this cycle."
        },
        kernel_profiling: {
          status: "NOT MEASURED",
          fusion_coverage: null,
          registers: null,
          spills_local_mem: null,
          shared_mem_bytes: null,
          dominant_stalls: null,
          note: "SM86 compiler register/spill reports and hardware stall counters not collected."
        }
      },
      verification: {
        note: "Runner receipt emitted without completed real-model inference benchmark."
      },
      coherence: null,
      single_stream: null,
      kernels: [],
      layer0_probe: [],
      responses_api: []
    }' > "$tmp_json"
  mv -f "$tmp_json" "$CYCLE_JSON"

  {
    printf '# server60-autoresearch Test & Benchmark Cycle Results\n\n'
    printf -- '- **Mode**: `%s` (`engine_mode=%s`, `is_real_model=false`) | **Elapsed**: `%ss` / `%ss` cap (timed_out=`%s`, exit=`%s`)\n' \
      "$mode_label" "$engine_mode" "$elapsed_s" "$MAX_CYCLE_SECONDS" "$timed_out" "$exit_code"
    write_hardware_summary
    printf -- '- **Revision**: `%s` (dirty=`%s`, model_snapshot=`%s`)\n' \
      "${git_short:-unknown}" "$git_dirty_bool" "${model_snap:-not resolved}"
    printf -- '- **Stages**: build=`%s`, unit_tests=`%s`, cuda_kernels=`%s`, benchmark=`%s`\n' \
      "$build_st" "$unit_st" "$cuda_st" "$bench_st"
    if [[ -n "$failure_msg" ]]; then
      printf -- '- **Failure**: `%s`\n' "$failure_msg"
    fi
    printf -- '- **Receipt**: `%s`\n\n' "$CYCLE_JSON"
    printf '## Validation, Precision, Context & KV Capacity\n\n'
    printf -- '- **Native Precision**: `NOT VALIDATED`\n'
    printf -- '- **Full Context**: `NOT VALIDATED`\n'
    printf -- '- **Output Quality**: `NOT VALIDATED`\n'
    printf -- '- **KV Capacity**: `NOT MEASURED`\n'
    printf -- '- **Single-Stream & Concurrent Throughput**: `not measured`\n'
    printf -- '- **SM86 Kernel Benchmarks & Profiling**: `not measured`\n'
  } > "$tmp_md"
  mv -f "$tmp_md" "$LATEST_MD"

  echo "Wrote fallback receipt ${CYCLE_JSON} and ${LATEST_MD}" >&2
}

# Run external API/agent benchmarks or verification commands through the same hard wall-clock guard.
# If the command writes its own fresh cycle JSON and updates latest.md, preserve them; otherwise
# emit a structured receipt (recording executable name only, never raw arguments/headers).
if [[ "${1:-}" == "--command" ]]; then
  shift
  if (( $# == 0 )); then
    emit_fallback_receipt "Command" "not_run" 2 false "Missing command after --command" \
      "not_run" "not_run" "not_run" "" "fail" "external_command"
    exit 2
  fi

  CMD_BIN="$(basename -- "$1")"
  MARKER="$(mktemp)"
  set +e
  COMMAND_BUDGET="$(remaining_secs)"
  rc=124
  if (( COMMAND_BUDGET > 0 )); then
    timeout --signal=TERM --kill-after="${KILL_AFTER}" "${COMMAND_BUDGET}" "$@"
    rc=$?
  fi
  set -e

  has_fresh_json=false
  if [[ -n "$(find results -maxdepth 1 -name 'cycle-*.json' -newer "$MARKER" 2>/dev/null | head -n 1)" ]]; then
    has_fresh_json=true
  fi
  has_fresh_md=false
  if [[ -s "$LATEST_MD" && "$LATEST_MD" -nt "$MARKER" ]]; then
    has_fresh_md=true
  fi
  rm -- "$MARKER"

  if [[ "$has_fresh_json" != "true" || "$has_fresh_md" != "true" ]]; then
    timed_out=false
    fail_msg=""
    bench_st="pass"
    if is_timeout_rc "$rc"; then
      timed_out=true
      bench_st="timeout"
      fail_msg="External --command (${CMD_BIN}) timed out after ${INNER_CAP}s (cap=${MAX_CYCLE_SECONDS}s, exit=${rc})"
    elif (( rc != 0 )); then
      bench_st="fail"
      fail_msg="External --command (${CMD_BIN}) failed with exit ${rc}"
    fi
    emit_fallback_receipt "Command" "external" "$rc" "$timed_out" "$fail_msg" \
      "not_run" "not_run" "not_run" "not run in --command wrapper" "$bench_st" "command:${CMD_BIN}"
  fi
  exit "$rc"
fi

if [[ "${1:-}" == "--mode" ]]; then
  MODE="${2:-}"
  EXTRA_BENCH_ARGS=("${@:3}")
else
  MODE="${1:-mock}"
  EXTRA_BENCH_ARGS=("${@:2}")
fi

case "$MODE" in
  probe) MODE_TITLE="Probe"; ENGINE_MODE="probe" ;;
  mock)  MODE_TITLE="Mock";  ENGINE_MODE="mock" ;;
  rig)   MODE_TITLE="Rig";   ENGINE_MODE="rig" ;;
  *)
    emit_fallback_receipt "Unknown" "not_run" 2 false "Unsupported mode '${MODE}' (expected --mode rig, --mode probe, --mode mock, or --command)" \
      "not_run" "not_run" "not_run" "" "fail" "invalid_mode"
    exit 2
    ;;
esac

require_idle_rig() {
  local reason=""
  if [[ "$CYCLE_MAYA_PROCESSES_JSON" == "null" ]]; then
    reason="Could not check for live Project Maya processes"
  elif [[ "$CYCLE_MAYA_PROCESSES_JSON" != "[]" ]]; then
    reason="Project Maya is running; ${MODE} mode requires an idle rig"
  elif ! jq -e '.aggregate_vram_gib != null' <<< "$CYCLE_HARDWARE_JSON" >/dev/null; then
    reason="Could not confirm VRAM headroom across all four RTX 3090s"
  fi
  if [[ -n "$reason" ]]; then
    echo "ERROR: $reason" >&2
    emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" 1 false "$reason" \
      "${BUILD_ST:-not_run}" "${UNIT_ST:-not_run}" "${CUDA_ST:-not_run}" "${CUDA_DETAIL:-}" \
      "not_run" "responses_api_agentic_coding_shared_prefix"
    exit 1
  fi
}

if [[ "$MODE" != "mock" ]]; then
  require_idle_rig
fi

echo "=== server60-autoresearch test cycle (cap=${MAX_CYCLE_SECONDS}s, inner_cap=${INNER_CAP}s, mode=${MODE}, stamp=${CYCLE_STAMP}) ==="

BUILD_ST="not_run"
UNIT_ST="not_run"
CUDA_ST="not_run"
CUDA_DETAIL=""
BENCH_ST="not_run"
TIMED_OUT=false
FAILURE_MSG=""
EXIT_CODE=0

run_bounded_step() {
  local rem
  rem="$(remaining_secs)"
  if (( rem <= 0 )); then
    return 124
  fi
  set +e
  timeout --signal=TERM --kill-after="${KILL_AFTER}" "${rem}" "$@"
  local rc=$?
  set -e
  return "$rc"
}

# [1/3] Build release workspace (CPU compilation only; no CUDA runtime init)
echo "[1/3] Building release workspace (Rust 1.100.0 + znver2 + CUDA 12.4 sm_86)..."
if run_bounded_step cargo build --release --workspace; then
  BUILD_ST="pass"
else
  rc=$?
  EXIT_CODE=$rc
  if is_timeout_rc "$rc"; then
    BUILD_ST="timeout"
    TIMED_OUT=true
    FAILURE_MSG="cargo build --release --workspace timed out within ${MAX_CYCLE_SECONDS}s cap (exit ${rc})"
  else
    BUILD_ST="fail"
    FAILURE_MSG="cargo build --release --workspace failed (exit ${rc})"
  fi
  emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" "$EXIT_CODE" "$TIMED_OUT" "$FAILURE_MSG" \
    "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
  exit "$EXIT_CODE"
fi

# [1b/3] Formal TLA+ state-machine verification (CPU only).
echo "[1b/3] Verifying TLA+ state-machine specs with everystate..."
if run_bounded_step "${ROOT_DIR}/scripts/verify_specs.sh"; then
  :
else
  rc=$?
  UNIT_ST="fail"
  if is_timeout_rc "$rc"; then
    UNIT_ST="timeout"
    TIMED_OUT=true
  fi
  FAILURE_MSG="everystate formal spec verification failed (exit ${rc})"
  emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" "$rc" "$TIMED_OUT" "$FAILURE_MSG" \
    "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
  exit "$rc"
fi

# [2/3] Workspace unit tests (CPU/mock always; ds-cuda GPU tests skipped in mock mode)
echo "[2/3] Running CPU/mock workspace unit tests..."
if run_bounded_step cargo test --release --workspace --exclude ds-cuda -- --skip rig_ --nocapture; then
  UNIT_ST="pass"
else
  rc=$?
  EXIT_CODE=$rc
  if is_timeout_rc "$rc"; then
    UNIT_ST="timeout"
    TIMED_OUT=true
    FAILURE_MSG="CPU/mock unit tests timed out within ${MAX_CYCLE_SECONDS}s cap (exit ${rc})"
  else
    UNIT_ST="fail"
    FAILURE_MSG="CPU/mock unit tests failed (exit ${rc})"
  fi
  emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" "$EXIT_CODE" "$TIMED_OUT" "$FAILURE_MSG" \
    "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
  exit "$EXIT_CODE"
fi

if [[ "$MODE" == "mock" ]]; then
  CUDA_ST="not_run"
  CUDA_DETAIL="mock mode: GPU/CUDA tests intentionally skipped"
  echo "[2b/3] Skipping ds-cuda GPU tests in mock mode."
else
  observe_server60
  require_idle_rig
  echo "[2b/3] Running SM86 ds-cuda GPU tests..."
  if run_bounded_step cargo test --release -p ds-cuda -- --nocapture; then
    CUDA_ST="pass"
  else
    rc=$?
    EXIT_CODE=$rc
    if is_timeout_rc "$rc"; then
      CUDA_ST="timeout"
      TIMED_OUT=true
      FAILURE_MSG="ds-cuda GPU tests timed out within ${MAX_CYCLE_SECONDS}s cap (exit ${rc})"
    else
      CUDA_ST="fail"
      FAILURE_MSG="ds-cuda GPU tests failed (exit ${rc})"
    fi
    emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" "$EXIT_CODE" "$TIMED_OUT" "$FAILURE_MSG" \
      "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
    exit "$EXIT_CODE"
  fi
fi

# [3/3] Benchmark sweep
if [[ "$MODE" != "mock" ]]; then
  observe_server60
  require_idle_rig
fi
REMAINING="$(remaining_secs)"
if (( REMAINING < 10 )); then
  TIMED_OUT=true
  BENCH_ST="not_run"
  FAILURE_MSG="Remaining budget (${REMAINING}s) too small for ds-bench within ${MAX_CYCLE_SECONDS}s cap"
  emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" 124 true "$FAILURE_MSG" \
    "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
  exit 124
fi

echo "[3/3] Running ds-bench (remaining budget=${REMAINING}s, mode=${MODE})..."
BENCH_CMD=(
  ./target/release/ds-bench
  --mode "$MODE"
  --max-seconds "$REMAINING"
  --results-dir results
  --cycle-stamp "$CYCLE_STAMP"
  --cycle-start-unix "$START_TS"
  --cycle-cap-seconds "$MAX_CYCLE_SECONDS"
  --build-status "$BUILD_ST"
  --unit-tests-status "$UNIT_ST"
  --cuda-tests-status "$CUDA_ST"
)
if [[ -n "$CUDA_DETAIL" ]]; then
  BENCH_CMD+=(--cuda-tests-detail "$CUDA_DETAIL")
fi
if (( ${#EXTRA_BENCH_ARGS[@]} > 0 )); then
  BENCH_CMD+=("${EXTRA_BENCH_ARGS[@]}")
fi

BENCH_MARKER="$(mktemp)"
set +e
timeout --signal=TERM --kill-after="${KILL_AFTER}" "${REMAINING}" "${BENCH_CMD[@]}"
rc=$?
set -e

has_fresh_pair=false
if [[ -s "$CYCLE_JSON" && "$CYCLE_JSON" -nt "$BENCH_MARKER" && -s "$LATEST_MD" && "$LATEST_MD" -nt "$BENCH_MARKER" ]]; then
  has_fresh_pair=true
fi
rm -- "$BENCH_MARKER"

if [[ "$has_fresh_pair" != "true" ]]; then
  if is_timeout_rc "$rc"; then
    TIMED_OUT=true
    BENCH_ST="timeout"
    FAILURE_MSG="ds-bench timed out after ${REMAINING}s (cap=${MAX_CYCLE_SECONDS}s, exit=${rc})"
  elif (( rc != 0 )); then
    BENCH_ST="fail"
    FAILURE_MSG="ds-bench exited with code ${rc} without publishing both ${CYCLE_JSON} and ${LATEST_MD}"
  else
    BENCH_ST="fail"
    FAILURE_MSG="ds-bench exited 0 without publishing both ${CYCLE_JSON} and ${LATEST_MD}"
    rc=1
  fi
  emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" "$rc" "$TIMED_OUT" "$FAILURE_MSG" \
    "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
else
  # Include the runner's passive observation in successful ds-bench receipts.
  jq --argjson hardware "$CYCLE_HARDWARE_JSON" --argjson maya "$CYCLE_MAYA_PROCESSES_JSON" \
    '.hardware += $hardware | .service_state.project_maya_processes = $maya' "$CYCLE_JSON" \
    > "${CYCLE_JSON}.tmp.$$"
  mv -- "${CYCLE_JSON}.tmp.$$" "$CYCLE_JSON"
  {
    printf '\n## Passive hardware observation\n\n'
    write_hardware_summary
  } >> "$LATEST_MD"
fi

exit "$rc"
