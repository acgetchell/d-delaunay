"""Offline PATH commands for the shared tooling tests."""

import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def record_update(args: list[str]) -> int:
    """Return the requested failure status at the selected update stage."""
    log = Path("calls.jsonl")
    with log.open("a", encoding="utf-8") as stream:
        print(json.dumps(args), file=stream)
    with Path("profiles.txt").open("a", encoding="utf-8") as stream:
        print(os.environ.get("CARGO_BUILD_PROFILE", ""), file=stream)
    return 23 if len(log.read_text(encoding="utf-8").splitlines()) == int(os.environ.get("FAIL_STEP", "0")) else 0


def validation(args: list[str], source: str, *, stale: bool, execute: bool) -> int:
    """Exercise real rendering and publication with deterministic figure files."""
    sys.path.insert(0, source)
    rendering = importlib.import_module("notebook_validation_rendering")
    if execute and "execute" in args:
        generated = Path("target/notebooks/01_validation/validation_figures")
        generated.mkdir(parents=True)
        for name in rendering.EXPECTED_VALIDATION_FIGURE_NAMES:
            shutil.copyfile(Path("docs/assets/validation") / name, generated / name)
        if stale:
            first, second, *_ = rendering.EXPECTED_VALIDATION_FIGURE_NAMES
            shutil.copyfile(generated / second, generated / first)
        destination = os.environ.get("DELAUNAY_VALIDATION_DOC_FIGURE_DIR")
        Path("publish-switch.txt").write_text(destination or "", encoding="utf-8")
        if destination is not None and destination != "":
            rendering.publish_validation_figure_set(generated, Path(destination))
    elif "notebook_validation_rendering" in args:
        return int(rendering.main(args[args.index("notebook_validation_rendering") + 1 :]))
    return 0


def git(args: list[str], *, diverged: bool) -> None:
    """Model repository identity and record read-only queries."""
    if diverged:
        print("a" * 40 if "ls-remote" not in args else "b" * 40 + "\trefs/heads/main")
        return
    with Path(os.environ["GIT_LOG"]).open("a", encoding="utf-8") as stream:
        print(json.dumps(args), file=stream)
    if "ls-remote" in args:
        print("a" * 40 + "\trefs/heads/main")
    elif "--show-toplevel" in args:
        sys.stdout.buffer.write(os.fsencode(Path.cwd()) + b"\n")
    elif "--verify" in args or "merge-base" in args:
        print("a" * 40)


def review(args: list[str], mode: str, report: str, status: int) -> int:
    """Emit a local review result, failure or partial coverage."""
    if args == ["--version"]:
        print("0.7.7")
        return 0
    if mode == "marker":
        Path(os.environ["REVIEW_MARKER"]).touch()
        return 0
    if mode == "review":
        Path(os.environ["REVIEW_LOG"]).write_text(json.dumps(args), encoding="utf-8")
    elif "--base=review-base" not in args:
        raise AssertionError(args)
    if status == 0:
        result: dict[str, object] = {"type": "complete", "status": "review_completed", "findings": 0, "reviewedFiles": [report]}
        if mode == "coverage" and os.environ.get("SKIP_REPORT") == "1":
            result.update(reviewedFiles=[], unreviewedFiles=[{"path": report, "reason": "diff_too_large"}])
        print(json.dumps(result))
    return status


def git_cli() -> None:
    """Supply a clean repository through a native Git entry point."""
    git(sys.argv[1:], diverged=False)


def review_cli() -> int:
    """Propagate the selected provider status through a native entry point."""
    return review(sys.argv[1:], "review", "AGENTS.md", int(os.environ["REVIEW_STATUS"]))


def main(args: list[str]) -> int:
    """Dispatch one checked fixture mode with data from the adjacent file."""
    config = json.loads(Path(__file__).with_suffix(".json").read_bytes())
    mode = config["mode"]
    if mode == "update":
        return record_update(args)
    if mode == "render":
        return validation(args, config["source"], stale=config.get("stale", False), execute="stale" in config)
    if mode == "controller":
        if args[:5] != ["run", "--locked", "--group", "dev", "research-repo-tools"]:
            raise AssertionError(args)
        return subprocess.run(  # noqa: S603 - isolated fixture interpreter and arguments from the test
            [sys.executable, "-I", "-m", "research_repo_tools", *args[5:]], check=False
        ).returncode
    if mode in {"review", "coverage", "marker"}:
        return review(args, mode, config.get("report", "AGENTS.md"), config.get("status", 0))
    if mode == "git":
        git(args, diverged=config.get("diverged", False))
    elif mode == "changelog":
        print(config["generated"])
    else:
        raise ValueError(mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
