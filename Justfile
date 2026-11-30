# Build the full workspace in release mode.
build:
    cargo build --release --locked --workspace

# Build and install the release ds CLI into Cargo's bin directory.
install:
    cargo install --profile release --locked --path crates/ds-cli --bin ds --force

# Exhaustively model-check all TLA+ state machines + broken-mutation checks via everystate.
verify-specs:
    ./scripts/verify_specs.sh

# Run Rust trace-conformance tests (`everystate conform`) across engine, server, and CLI.
test-conform:
    cargo test --release -p ds-frontend everystate_conform_prefix_cache_thinking_trace -- --nocapture
    cargo test --release -p ds-engine everystate_conform_scheduler_lane_trace -- --nocapture
    cargo test --release -p ds-server everystate_conform_responses_sse_trace -- --nocapture
    cargo test --release -p ds-cli --bin ds printer_fsm_tests -- --nocapture
