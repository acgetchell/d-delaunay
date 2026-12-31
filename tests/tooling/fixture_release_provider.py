"""Offline providers for the isolated release-controller test."""

import hashlib
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

from research_repo_tools import dependency_provenance, release_evidence, release_workflow, toolchain
from research_repo_tools.cli import entrypoint
from research_repo_tools.evidence import deterministic_json


def acquisition() -> Path:
    """Resolve the scratch owner in the isolated child."""
    return Path(os.environ["RRT_RELEASE_ACQUISITION"])


def fetch(runtime: toolchain.Runtime, args: list[str]) -> int:
    """Record the selected manifest and managed Cargo home."""
    if args[:4] != ["cargo", "fetch", "--locked", "--manifest-path"]:
        raise AssertionError(args[:4])
    owner = acquisition()
    cache = owner / "cargo-home"
    home = runtime._managed_environment()[0]["CARGO_HOME"]  # noqa: SLF001 - verify the managed cache boundary
    if home == os.environ["SHELL_CACHE"]:
        raise AssertionError(home)
    cache.write_text(home, encoding="utf-8")
    with (owner / "manifests").open("a", encoding="utf-8") as stream:
        print(Path(args[4]).relative_to(Path.cwd()).as_posix(), file=stream)
    return 0


def dependencies(*args: object, **kwargs: object) -> None:
    """Require dependency checks to use the fetch cache."""
    if os.environ["CARGO_HOME"] != (acquisition() / "cargo-home").read_text(encoding="utf-8"):
        raise AssertionError(os.environ["CARGO_HOME"])


def signed(  # noqa: PLR0913 - mirrors the release evidence provider
    policy: object, version: str, commit: str, api: object, *, expected: bytes | None, backup: release_evidence.ArtifactBackup, **kwargs: object
) -> bytes:
    """Replay the original archive selection."""
    payload = b"original signed crate"
    archive = backup.directory / "456.zip"
    if backup.replay and archive.read_bytes() != payload:
        raise AssertionError(archive.read_bytes())
    archive.write_bytes(payload)
    selection = deterministic_json(
        {
            "policy": {
                "guarantee": "cargo-archive",
                "repository": "acgetchell/delaunay",
                "event": "push",
                "ref": "refs/heads/main",
                "signing_job": "release-evidence",
            },
            "package": {"name": "delaunay", "version": version},
            "run": {"id": 123, "run_attempt": 1, "head_sha": commit, "path": ".github/workflows/ci.yml"},
            "artifact": {"id": 456, "digest": "sha256:" + hashlib.sha256(payload).hexdigest()},
        }
    )
    if backup.replay and expected != selection:
        raise AssertionError(expected)
    return selection


def candidate(settings: object, *args: str) -> None:
    """Replay candidate acceptance against the original acquisition."""
    owner = acquisition()
    if args[:2] != ("evidence", "candidate"):
        raise AssertionError(args[:2])

    def value(option: str) -> str:
        return args[args.index(option) + 1]

    if Path(value("--payload")) != owner / "run.json":
        raise AssertionError(Path(value("--payload")))
    content = deterministic_json({"commit": value("--commit"), "acquisition": value("--acquisition-sha256")})
    if "--acceptance" in args and Path(value("--acceptance")).read_bytes() != content:
        raise AssertionError(Path(value("--acceptance")).read_bytes())
    Path(value("--output")).write_bytes(content)


def main() -> int:
    """Install offline providers only while running the requested CLI stage."""

    mode = sys.argv.pop(1)
    with (
        patch.object(toolchain, "run_command", fetch),
        patch.object(dependency_provenance, "check_release_dependencies", dependencies),
        patch.object(release_evidence, "verify_release_evidence", signed),
        patch.object(release_workflow, "_run", candidate),
    ):
        if mode == "controller":
            runpy.run_module("research_repo_tools", run_name="__main__", alter_sys=True)
            return 0
        if mode == "fetch":
            return entrypoint()
        raise ValueError(mode)


if __name__ == "__main__":
    raise SystemExit(main())
