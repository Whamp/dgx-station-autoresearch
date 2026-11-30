# Build the full workspace in release mode.
build:
    cargo build --release --locked --workspace

# Build and install the release ds CLI into Cargo's bin directory.
install:
    cargo install --profile release --locked --path crates/ds-cli --bin ds --force

# Exhaustively model-check all TLA+ state machines + broken-mutation checks via everystate (~0.7s).
verify-specs:
    ./scripts/verify_specs.sh

# Run Rust trace-conformance tests (`everystate conform`) across frontend, engine, server, and CLI.
test-conform:
    cargo test --release -p ds-frontend everystate_conform_prefix_cache_thinking_trace -- --nocapture
    cargo test --release -p ds-engine everystate_conform_ -- --nocapture
    cargo test --release -p ds-server everystate_conform_ -- --nocapture
    cargo test --release -p ds-cli --bin ds printer_fsm_tests -- --nocapture

# Run full fast verification suite: all TLA+ specs + mutations + workspace CPU & conform tests
# (safe to run alongside a live gb300 server; skips GPU-allocating `gb300_` tests).
test: verify-specs
    cargo test --release -p ds-arena -p ds-config -p ds-engram -p ds-weights -p ds-frontend -p ds-engine -p ds-server -- --skip gb300_
    cargo test --release -p ds-cli --bin ds -- --skip gb300_
