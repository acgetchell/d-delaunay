"""Exercise the managed scanner on copies of Delaunay's retained Criterion runs."""

import base64
import hashlib
import json
import os
import shutil
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import tomli_w
from research_repo_tools import config, security
from research_repo_tools.process import run_command

if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path("docs/performance-runs/runs")
CURRENT = "e736ac85e7715c81afbcb0d20ea925347408d86095c8e0af19f8fc4cf8aa5c90"
PREVIOUS = "4045fd56b9eeb632ab730c4e1700eed87c897425fc4c5579c204a97c2ea0024d"


def _findings(root: Path, scope: str) -> list[tuple[str, int, int, int]]:
    """Compare redacted JSON and SARIF identities, including the clipped spans."""
    report = root / f"target/security/gitleaks-{scope}.json"
    records = json.loads(report.read_bytes())
    results = json.loads(report.with_suffix(".sarif").read_bytes())["runs"][0]["results"]
    assert all(item["Match"] == "REDACTED" and item["Secret"] == item["Match"] for item in records)
    expected = sorted(
        (item["File"], item["RuleID"], item["Commit"], item["StartLine"], item["StartColumn"], item["EndLine"], item["EndColumn"]) for item in records
    )
    observed = []
    for result in results:
        (location,) = result["locations"]
        physical = location["physicalLocation"]
        region = physical["region"]
        assert region["snippet"]["text"] == "REDACTED"
        observed.append(
            (
                physical["artifactLocation"]["uri"],
                result["ruleId"],
                result["partialFingerprints"]["commitSha"],
                region["startLine"],
                region["startColumn"],
                region["endLine"],
                region["endColumn"],
            )
        )
    assert sorted(observed) == expected
    return [(path, line, start, end) for path, rule, _, line, start, _, end in expected if rule == "generic-api-key"]


def _scanner_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the Git history and native scanner policy local to this fixture."""
    for key in tuple(os.environ):
        if key.upper().startswith("GIT_"):
            monkeypatch.delenv(key)

    def git(*args: str) -> None:
        run_command("git", ["--no-pager", *args], cwd=tmp_path)

    git("init", "--template=")
    git("config", "core.hooksPath", str(tmp_path / "no-hooks"))
    git("config", "core.autocrlf", "false")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "commit.gpgSign", "false")
    (tmp_path / ".gitignore").write_bytes(b"target/\n")
    tools = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]
    scanner = tools["research-repo-tools"]["toolchain"]["binaries"]["gitleaks"]
    pins = {"uv": {"required-version": tools["uv"]["required-version"]}, "research-repo-tools": {"toolchain": {"binaries": {"gitleaks": scanner}}}}
    (tmp_path / "pyproject.toml").write_bytes(tomli_w.dumps({"tool": pins}).encode())


def test_managed_scanner_verifies_only_intact_criterion_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay the clipped hits without changing a real run or the scanner policy."""
    _scanner_checkout(tmp_path, monkeypatch)
    settings = config.load(root=tmp_path)

    def commit(message: str) -> None:
        run_command("git", ["--no-pager", "add", "."], cwd=tmp_path)
        run_command("git", ["--no-pager", "commit", "-m", message], cwd=tmp_path)

    inputs = [Path(".gitleaks.toml"), Path(".python-version")]
    inputs.extend(RUNS / run / name for run in (CURRENT, PREVIOUS) for name in ("run.json", "evidence.json"))
    for path in inputs:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, tmp_path / path)
    commit("Retained Criterion observations")
    assert security.scan_secrets(settings, include_verified_tukey=True) == 1
    for scope in ("history", "working"):
        hits = _findings(tmp_path, scope)
        assert {path for path, *_ in hits} == {(RUNS / run / "run.json").as_posix() for run in (CURRENT, PREVIOUS)}
        if scope == "working":
            # These three clipped spans previously needed per-run allowlists.
            assert {
                ((RUNS / CURRENT / "run.json").as_posix(), 3184, 23, 80),
                ((RUNS / CURRENT / "run.json").as_posix(), 4570, 23, 96),
                ((RUNS / PREVIOUS / "run.json").as_posix(), 10321, 29, 72),
            } <= set(hits)
    assert security.scan_secrets(settings) == 0
    for scope in ("history", "working"):
        assert not _findings(tmp_path, scope)

    # An intact payload under the wrong identity cannot inherit another run's proof.
    wrong = RUNS / hashlib.sha256(b"unverified run").hexdigest()
    shutil.copytree(tmp_path / RUNS / CURRENT, tmp_path / wrong)
    credential = base64.b64encode(b"synthetic scanner regression credential")
    neighbor = RUNS / PREVIOUS / "neighbor.txt"
    (tmp_path / neighbor).write_bytes(b"api_key=" + credential + b"\n")
    commit("Unverified run and adjacent synthetic credential")
    assert security.scan_secrets(settings) == 1
    for scope in ("history", "working"):
        assert {path for path, *_ in _findings(tmp_path, scope)} == {(wrong / "run.json").as_posix(), neighbor.as_posix()}
    for report in (tmp_path / "target/security").iterdir():
        assert credential not in report.read_bytes()
    for path in inputs:
        assert (tmp_path / path).read_bytes() == (ROOT / path).read_bytes()
