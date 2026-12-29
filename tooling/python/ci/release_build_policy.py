"""Compare the v0.8.5 and v0.8.6 Cargo policies in the common release harness."""

import json
import os
from pathlib import Path

from research_repo_tools.cargo_fingerprint import cargo_fingerprint

# RRT v1 fingerprints the entire features and profile tables. These two
# policies differ only in the unused, empty count-calls feature and the
# dev/release trim-paths defaults. Both phases explicitly trim the perf
# build. Each original Cargo.toml remains part of its own source evidence.
RELEASE_POLICIES = (
    "1c49083f3c136104ff80814782030f3dd48eba07ebcb672ec4eed9f34f179b89",
    "24690f04cabfd3d5606f89d826c76a064279bec2e1531dd22b987c863c067c19",
)


def release_build_policy() -> dict[str, object]:
    """Retain all RRT inputs and identify the two reviewed policies as comparable."""
    record = cargo_fingerprint(Path.cwd())
    if (
        os.environ.get("CARGO_PROFILE_PERF_TRIM_PATHS") == "all"
        and set(record) == {"schema", "manifest_sha256", "configuration_sha256", "environment_sha256"}
        and record["schema"] == "research-repo-tools/cargo-build-fingerprint/v1"
        and record["manifest_sha256"] in RELEASE_POLICIES
    ):
        # Give the comparison its own schema. Neither native digest alone
        # describes both manifests. Any other policy requires an exact match.
        return {
            "schema": "delaunay/release-build-policy/v1",
            "compatible_manifest_sha256": RELEASE_POLICIES,
            "configuration_sha256": record["configuration_sha256"],
            "environment_sha256": record["environment_sha256"],
        }
    return dict(record)


if __name__ == "__main__":
    print(json.dumps(release_build_policy(), allow_nan=False, sort_keys=True))
