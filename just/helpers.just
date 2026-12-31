[private]
_bench-pachner-stress samples:
    #!/usr/bin/env bash
    set -euo pipefail

    samples={{ quote(samples) }}

    require_positive_integer() {
        local name="$1"
        local value="$2"
        if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
            echo "ERROR: $name must be a positive integer, got: $value" >&2
            exit 2
        fi
    }

    require_positive_integer "samples" "$samples"

    if (( samples < 10 )); then
        echo "ERROR: samples must be at least 10 because Criterion requires sample_size >= 10." >&2
        exit 2
    fi

    echo "Pachner stress Criterion fixture benchmark: ${samples} samples."
    env CRIT_SAMPLE_SIZE="$samples" \
        {{ managed }} cargo bench --locked --profile perf --features bench --bench pachner_stress -- --noplot

# Local CI shares one completed setup/policy phase before independent lanes start.
[parallel]
[private]
_ci-execution: _ci-rust-execution test-python

# Keep every operation using the checkout's Cargo outputs in one sequential lane.
[private]
_ci-rust-execution: test-rust bench-compile examples

# Synchronize once before checks and concurrent execution borrow this environment.
[private]
_ci-setup: _ensure-toolchain
    {{ managed }} uv sync --locked --managed-python --group dev --group notebooks

_ensure-executable name: _ensure-uv
    {{ rrt }} validation require {{ quote(name) }}

# Verify shfmt even when there are no shell files to format.
_ensure-shfmt: _ensure-uv
    uv run --locked --group dev shfmt --version > /dev/null

_ensure-toolchain:
    uv run --locked --no-sync --no-python-downloads research-repo-tools toolchain check

_ensure-uv:
    uv run --locked --no-sync --no-python-downloads research-repo-tools --version > /dev/null

# Figure recipes set DELAUNAY_BINARY to the repository-local perf binary.
[private]
_notebook-figure-cli:
    {{ managed }} cargo build --locked --target-dir target --profile perf --features cli --bin delaunay

[private]
_pachner-stress-dim label vertices attempts validate_every output_dir mode:
    #!/usr/bin/env bash
    set -euo pipefail

    label={{ quote(label) }}
    vertices={{ quote(vertices) }}
    attempts={{ quote(attempts) }}
    validate_every={{ quote(validate_every) }}
    output_dir={{ quote(output_dir) }}
    mode={{ quote(mode) }}

    require_positive_integer() {
        local name="$1"
        local value="$2"
        if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
            echo "ERROR: $name must be a positive integer, got: $value" >&2
            exit 2
        fi
    }

    require_positive_integer "vertices" "$vertices"
    require_positive_integer "attempts" "$attempts"
    require_positive_integer "validate_every" "$validate_every"
    case "$mode" in
        round-trip|random-walk) ;;
        *)
            echo "ERROR: unsupported Pachner stress mode: $mode" >&2
            exit 2
            ;;
    esac

    mkdir -p "$output_dir"

    echo "Pachner stress ${label}/${mode}: ${vertices} vertices, ${attempts} workload steps."
    echo "Validation scope: topology (Levels 1-3; Level 4 realization overlap scan deferred to #482)."
    {{ managed }} cargo run --locked --profile perf --features cli --bin pachner-stress -- \
        --dimension "$label" \
        --mode "$mode" \
        --vertices "$vertices" \
        --attempts "$attempts" \
        --validate-every "$validate_every" \
        --progress-csv "$output_dir/progress.csv" \
        --summary-json "$output_dir/summary.json"

# Keep the managed launcher in this checkout while running Cargo against the selected source.
[positional-arguments]
[private]
_profile-run workdir requested_toolchain requested_ref revision dirty run_dir:
    #!/usr/bin/env bash
    set -euo pipefail
    workdir="$1"
    requested_toolchain="$2"
    run_dir="$6"
    mkdir -p "$run_dir"
    echo "Profiling ci_performance_suite on $3 with $requested_toolchain in $run_dir"
    rustup toolchain install "$requested_toolchain" --profile minimal
    rustc_version="$(rustup run "$requested_toolchain" rustc --version)"
    cargo_version="$(rustup run "$requested_toolchain" cargo --version)"
    {
        echo "# Profile Run"
        echo
        echo "- Code ref: $3"
        echo "- Workdir: $workdir"
        echo "- Commit: $4"
        echo "- Dirty tree: $5"
        echo "- Requested toolchain: $requested_toolchain"
        echo "- rustc: $rustc_version"
        echo "- cargo: $cargo_version"
        echo "- Cargo profile: cargo bench --profile perf"
        echo "- Benchmark harness: ci_performance_suite"
    } > "$run_dir/profile_metadata.md"

    CARGO_TARGET_DIR="$run_dir/target" \
        {{ managed }} bash -c 'cd "$1" && exec rustup run "$2" cargo bench --profile perf --bench ci_performance_suite' \
            profile "$workdir" "$requested_toolchain" 2>&1 | tee "$run_dir/ci_performance_suite.log"

[private]
_validation-doc-figures-check-if-canonical:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "$(uname -s)" == "Darwin" ]]; then
        just validation-doc-figures-check
    else
        echo "Skipping canonical validation-figure byte comparison outside macOS."
    fi
