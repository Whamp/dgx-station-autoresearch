# Build the full workspace in release mode.
build:
    cargo build --release --locked --workspace

# Build and install the release ds CLI into Cargo's bin directory.
install:
    cargo install --profile release --locked --path crates/ds-cli --bin ds --force
