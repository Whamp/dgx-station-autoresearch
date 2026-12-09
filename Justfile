# Build the full workspace in release mode.
build:
    cargo build --release --locked --workspace

# Build and install the release ds CLI into Cargo's bin directory.
install:
    cargo install --profile release --locked --path crates/ds-cli --bin ds --force

# Check 27 TLA+ configurations and 43 broken mutations on the CPU.
verify-specs:
    @command -v everystate >/dev/null || { echo 'everystate is required on PATH. Install it with cargo install everystate.' >&2; exit 127; }
    ./scripts/run_test_cycle.sh --command ./scripts/verify_specs.sh

# Run the CPU-only Rust trace-conformance tests.
test-conform: verify-specs
    ./scripts/run_test_cycle.sh --command cargo test --release -p ds-frontend -p ds-engine -p ds-server -p ds-cli everystate_conform_ -- --skip rig_ --nocapture

# Strict whole-workspace lints (BeautifulRust); any warning fails.
clippy:
    cargo clippy --release --workspace --all-targets -- -D warnings

# Run the formal checks, strict lints and workspace CPU tests alongside live Project Maya.
test: verify-specs clippy
    ./scripts/run_test_cycle.sh --command cargo test --release --workspace --exclude ds-cuda -- --skip rig_

# Measure C=1, C=2 and C=4 throughput on a 3-turn shared-prefix coding task against live ds serve (<=300s).
bench url="http://127.0.0.1:8002":
    ./scripts/run_test_cycle.sh --command uv run --quiet python scripts/bench_coding.py --url {{url}}

# Run the Pi SDK + just-bash in-memory coding-agent benchmark (zero files left behind, <=300s).
bench-pi url="http://127.0.0.1:8002":
    cd benchmarks/pi-coding-bench && ([ -x dist/pi-coding-bench ] || bun run build)
    ./scripts/run_test_cycle.sh --command benchmarks/pi-coding-bench/dist/pi-coding-bench --url {{url}} --thinking medium --greedy --emit-metrics

# Run ~10 minutes of stratified MMLU-Pro (100 cases across 2x <=300s bounded cycles at C=4).
bench-mmlu url="http://127.0.0.1:8002/v1":
    #!/usr/bin/env bash
    set -euo pipefail
    LOG_DIR="evals/logs/mmlu-pro-10m-$(date -u +%Y%m%d-%H%M%S)"
    mkdir -p "$LOG_DIR"
    for slice in 0:50 50:100; do
      ./scripts/run_test_cycle.sh --command uv run --project evals python evals/run.py \
        --tasks ds_mmlu_pro_200 --mmlu-samples 200 --slice "$slice" \
        --base-url "{{url}}" --max-connections 4 --temperature 1.0 \
        --reasoning-effort low --timeout 120 --log-dir "$LOG_DIR"
    done
    echo "MMLU-Pro (10m / 100 cases) logs: $LOG_DIR"

# Run full 200/200 stratified MMLU-Pro across 4x <=300s bounded cycles at C=4.
bench-mmlu-full url="http://127.0.0.1:8002/v1":
    #!/usr/bin/env bash
    set -euo pipefail
    LOG_DIR="evals/logs/mmlu-pro-full-$(date -u +%Y%m%d-%H%M%S)"
    mkdir -p "$LOG_DIR"
    for slice in 0:50 50:100 100:150 150:200; do
      ./scripts/run_test_cycle.sh --command uv run --project evals python evals/run.py \
        --tasks ds_mmlu_pro_200 --mmlu-samples 200 --slice "$slice" \
        --base-url "{{url}}" --max-connections 4 --temperature 1.0 \
        --reasoning-effort low --timeout 120 --log-dir "$LOG_DIR"
    done
    echo "MMLU-Pro (full 200/200) logs: $LOG_DIR"

# Run 12 Terminal-Bench trials at C=4 in bounded cycles.
bench-terminal url="http://127.0.0.1:8002/v1":
    uv run --project evals python evals/terminal_campaign.py --trials 12 --concurrency 4 --base-url "{{url}}" --continue-task-errors

# Run the full Terminal-Bench suite at C=4 in bounded cycles.
bench-terminal-full url="http://127.0.0.1:8002/v1":
    uv run --project evals python evals/terminal_campaign.py --trials 89 --concurrency 4 --base-url "{{url}}" --continue-task-errors
