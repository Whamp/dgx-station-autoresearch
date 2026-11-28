#!/usr/bin/env bash
# One local Terminal-Bench task over Responses; a smoke test, not a suite score.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" != "--inside-cycle" ]]; then
  exec ./scripts/run_test_cycle.sh --command bash "$0" --inside-cycle
fi

stamp="$(date -u +%Y%m%d-%H%M%S)"
run_dir="$PWD/results/terminal-bench-$stamp"
mkdir -p "$run_dir"
exec > >(tee "$run_dir/run.log") 2>&1
export PATH="$HOME/.local/bin:$PATH"
export OPENAI_API_KEY=local OPENAI_API_BASE="${DS_BENCH_BASE_URL:-http://127.0.0.1:8081/v1}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
# Do not forward unrelated host credentials into the benchmark.
unset HF_TOKEN AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN \
  AZURE_OPENAI_API_KEY GOOGLE_API_KEY GITHUB_TOKEN ANTHROPIC_API_KEY SHOPIFY_API_KEY || true
start=$SECONDS
status=failed
exception=""
rc=1
finish() {
  trap - EXIT
  nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.free --format=csv > "$run_dir/gpu-after.csv" 2>&1 || true
  curl -fsS --max-time 3 "${OPENAI_API_BASE%/v1}/health" > "$run_dir/health-after.json" || true
  jq -n --arg status "$status" --argjson exit_code "$rc" \
    --arg endpoint "$OPENAI_API_BASE" --arg artifacts "$run_dir" \
    --arg exception "$exception" --argjson elapsed "$((SECONDS-start))" \
    '{benchmark:"terminal-bench@2.0",scope:"one-task capped smoke test; not a suite score",
      task:"polyglot-c-py",agent:"terminus-2",transport:"responses",endpoint:$endpoint,
      status:$status,exception:$exception,exit_code:$exit_code,elapsed_seconds:$elapsed,artifacts:$artifacts,
      build:"not run (installed release binary)",unit_tests:"not run",cuda_kernel_tests:"not run",
      single_stream:{ttft_ms:null,itl_ms:null,decode_tps:null,e2e_tps:null,status:"not measured by this agent smoke test"},
      concurrent_agentic_tps:{status:"not measured",concurrency:1},
      kernel_microbenchmarks:{status:"not run",hbm_bandwidth:null,grace_bandwidth:null,latency:null},
      gpu_state:"see artifacts/gpu-after.csv"}' | tee "results/cycle-$stamp.json"
  {
    printf '# Terminal-Bench smoke test — %s\n\n' "$stamp"
    printf -- '- Status: **%s** (exit %s), elapsed %ss\n' "$status" "$rc" "$((SECONDS-start))"
    printf -- '- Endpoint: `%s` (Responses API, real GB300 engine)\n' "$OPENAI_API_BASE"
    printf -- '- Exception: %s\n' "${exception:-none}"
    printf -- '- Generation preflight: see `preflight.json` and `preflight-seconds.txt` in receipts.\n'
    printf -- '- One `polyglot-c-py` task, Terminus-2, shared preflight/eval budget / 300s hard cycle cap.\n'
    printf -- '- Not a full-suite score. Throughput, unit tests and kernel benchmarks not measured.\n'
    printf -- '- Receipts: `%s`\n' "$run_dir"
  } | tee results/latest.md
}
trap finish EXIT
curl -fsS --max-time 3 "${OPENAI_API_BASE%/v1}/health" | tee "$run_dir/health-before.json"
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.free --format=csv > "$run_dir/gpu-before.csv"
# Health is only frontend liveness. Check that the real engine returns generated tokens.
if ! curl -fsS --max-time 20 "$OPENAI_API_BASE/responses" \
  -H 'Content-Type: application/json' \
  -d '{"model":"current","input":"Reply with OK.","max_output_tokens":16,"stream":false,"temperature":0.6}' \
  -o "$run_dir/preflight.json" -w '%{time_total}\n' | tee "$run_dir/preflight-seconds.txt"; then
  status=preflight_failed
  exception="Generation preflight did not return successfully within 20 seconds"
  exit 1
fi
if ! jq -e '.usage.output_tokens > 0' "$run_dir/preflight.json"; then
  status=preflight_failed
  exception="Generation preflight returned no output tokens"
  exit 1
fi
jq '{status,usage,output}' "$run_dir/preflight.json"
# Use the cached official task unchanged; no solution or verifier files go to the model.
task_path="${DS_BENCH_TASK_PATH:-$HOME/.cache/harbor/tasks/mQoDwFSymGYHYWpETANa3y/polyglot-c-py}"
jq -n --arg base "$OPENAI_API_BASE" --arg jobs "$run_dir/jobs" --arg task "$task_path" \
  '{job_name:"ds-terminal-smoke",jobs_dir:$jobs,n_concurrent_trials:1,
    agent_timeout_multiplier:0.22,verifier_timeout_multiplier:0.05,
    environment_build_timeout_multiplier:0.1,agent_setup_timeout_multiplier:0.2,
    agents:[{name:"terminus-2",model_name:"openai/current",kwargs:{
      api_base:$base,use_responses_api:true,reasoning_effort:"high",temperature:0.6,
      record_terminal_session:false,model_info:{max_input_tokens:32768,max_output_tokens:8192,
      input_cost_per_token:0,output_cost_per_token:0,litellm_provider:"openai"}}}],
    tasks:[{path:$task}],environment:{type:"docker",force_build:true,delete:true}}' > "$run_dir/config.json"
# Share the budget with preflight; reserve time for cleanup and persisted receipts.
set +e
remaining=$((275 - (SECONDS-start)))
timeout --signal=TERM --kill-after=5 "$remaining" harbor run --config "$run_dir/config.json" --yes
rc=$?
set -e
if [[ "$rc" == 0 ]]; then
  status=completed
  result="$run_dir/jobs/ds-terminal-smoke/result.json"
  if [[ -f "$result" ]]; then
    jq '{n_total_trials,stats}' "$result"
    errors="$(jq '.stats.n_errored_trials // 0' "$result")"
    if (( errors > 0 )); then
      status=errored; rc=1
      exception="$(jq -r '[.stats.evals[]?.exception_stats // {} | keys[]] | unique | join(", ")' "$result")"
      if [[ "$exception" == *AgentTimeoutError* ]]; then status=agent_timed_out; fi
    fi
  fi
elif [[ "$rc" == 124 || "$rc" == 137 ]]; then
  status=timed_out
fi
exit "$rc"
