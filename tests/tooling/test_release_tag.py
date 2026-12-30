"""Exercise Delaunay's release recipes in a disposable Git repository."""

import os
import shutil
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml
from research_repo_tools.process import run_command

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[2]
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
TAG = f"v{VERSION}"


def test_release_tag_prepares_the_draft_without_a_duplicate_dependency_audit() -> None:
    """Branch filters stay intact while only the release workflow selects tags."""
    workflows = ROOT / ".github/workflows"
    triggers = yaml.safe_load((workflows / "audit.yml").read_bytes())[True]
    assert triggers["push"]["branches"] == ["**"]
    assert "tags" not in triggers["push"]
    assert triggers["push"]["paths"] == triggers["pull_request"]["paths"]
    assert {"**/Cargo.toml", "**/Cargo.lock", "pyproject.toml", "uv.lock"} <= set(triggers["push"]["paths"])
    assert triggers["schedule"]
    assert "workflow_dispatch" in triggers
    prepare = yaml.safe_load((workflows / "prepare-release.yml").read_bytes())
    assert prepare[True]["push"] == {"tags": ["v*"]}
    commands = "\n".join(step.get("run", "") for step in prepare["jobs"]["verify"]["steps"])
    assert "release dependency-builds" in commands
    assert "release cargo-fetch" in commands
    assert commands.index("release cargo-fetch") < commands.index("release runtime record") < commands.index("release evidence wait")


# Launch the installed CLI with offline providers in the isolated child. The
# checkout, version checks, selection replay, annotation and tag are real.
_LAUNCHER = Path(__file__).with_name("fixture_release_launcher.py").read_text(encoding="utf-8")


def _prepare_checkout(tmp_path: Path) -> Path:
    """Copy the consumer files that the installed release controller observes."""
    checkout = tmp_path / "release café"
    checkout.mkdir()
    shutil.copytree(ROOT / "just", checkout / "just")
    for name in (
        "justfile",
        ".python-version",
        "rust-toolchain.toml",
        "Cargo.toml",
        "Cargo.lock",
        "pyproject.toml",
        "uv.lock",
        "CITATION.cff",
        "CHANGELOG.md",
        "README.md",
        "REFERENCES.md",
        "tooling/release-workflow.toml",
        "tooling/release-evidence.toml",
        "dependency-sources.toml",
        "tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml",
        "tests/fixtures/checkpoint_no_float_roundtrip/Cargo.lock",
    ):
        (checkout / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, checkout / name)
    return checkout


def _prepare_controller(tmp_path: Path) -> tuple[Path, Path]:
    """Seed the controller identities and offline provider outside the checkout."""
    provider = tmp_path / "provider.py"
    shutil.copyfile(Path(__file__).with_name("fixture_release_provider.py"), provider)
    owner = tmp_path / "original acquisition"
    owner.mkdir()
    for name in ("acquisition", "publication"):
        (owner / f"{name}.sha256").write_text("a" * 64, encoding="utf-8")
    return owner, provider


@pytest.mark.parametrize("named", [False, True], ids=["default", "named-recovery"])
def test_tag_replays_the_same_acceptance_and_managed_cache(
    tmp_path: Path, native_console_scripts: Callable[[Path, str, dict[str, str]], Path], monkeypatch: pytest.MonkeyPatch, *, named: bool
) -> None:
    """A prerequisite failure must leave the tag absent and the original handoff reusable."""
    checkout = _prepare_checkout(tmp_path)
    owner, provider = _prepare_controller(tmp_path)
    tools = native_console_scripts(tmp_path / "external tools", _LAUNCHER, {"uv": "uv_main", "gh": "gh_main"})
    pin = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]["required-version"]
    inherited_probe = tmp_path / "unrelated-probe"
    monkeypatch.setenv("RUNTIME_PROBE", str(inherited_probe))
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith(("GIT_", "GH_", "GITHUB_"))}
    env.pop("RUNTIME_PROBE", None)
    env.update(
        TEST_UV_VERSION=pin.removeprefix("=="),
        TEST_INTERPRETER=sys.executable,
        PROVIDER=str(provider),
        PATH=str(tools) + os.pathsep + env["PATH"],
        RRT_RELEASE_ACQUISITION=str(owner),
        CARGO_HOME=str(tmp_path / "empty"),
        SHELL_CACHE=str(tmp_path / "empty"),
    )

    def git(*args: str) -> str:
        return run_command("git", ["--no-pager", *args], cwd=checkout, env=env).stdout.strip()

    def recipe(*args: str, success: bool = True) -> str:
        probe = owner / "runtime-probe"
        probe.unlink(missing_ok=True)
        result = run_command("just", args, env=env, cwd=checkout, check=False)
        assert not inherited_probe.exists()
        assert (result.returncode == 0) == success, result.stdout + result.stderr
        if args[0] != "release-fetch-dependencies":
            assert probe.is_file(), "the installed release runtime must independently verify uv"
        return result.stdout + result.stderr

    git("init", "-b", "main")
    for key, value in (
        ("user.name", "Fixture"),
        ("user.email", "fixture@example.invalid"),
        ("tag.gpgSign", "false"),
        ("commit.gpgSign", "false"),
        ("core.hooksPath", str(tmp_path / "no-hooks")),
    ):
        git("config", "--local", key, value)
    git("add", ".")
    git("commit", "-m", "Reviewed release")
    commit = git("rev-parse", "HEAD")
    recipe("release-fetch-dependencies")
    assert (owner / "manifests").read_text(encoding="utf-8").splitlines() == ["Cargo.toml", "tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml"]
    assert "missing accepted pre-tag evidence" in recipe("tag", TAG, success=False)
    assert not git("tag", "--list")
    recipe("release-evidence")
    state = tmp_path / "release-handoffs/acgetchell/delaunay" / TAG / commit
    acceptance = state / "acceptance.json"
    original = acceptance.read_bytes()
    assert commit in recipe("release-status")
    recipe("tag", "v0.0.0", success=False)
    recipe("tag", TAG, "--commit", "f" * 40, success=False)
    rejected = recipe("tag", TAG, "--acceptance", str(state / "evidence/acceptance.json"), success=False)
    assert "--acceptance must name the reviewed candidate acceptance at" in rejected
    preview = recipe("tag-preview", TAG, "--commit", commit, "--acceptance", str(acceptance))
    assert acceptance.read_bytes() == original
    assert not git("tag", "--list")
    options = ["--acceptance", str(acceptance), "--commit", commit] if named else []
    output = recipe("tag", TAG, *options)
    assert f"Created local annotated tag {TAG} at {commit}" in output
    assert git("cat-file", "-t", f"refs/tags/{TAG}") == "tag"
    assert git("rev-parse", f"refs/tags/{TAG}^{{commit}}") == commit
    annotation = git("for-each-ref", "--format=%(contents)", f"refs/tags/{TAG}")
    assert annotation
    # Git stores LF in the tag. The CLI can print the same text with CRLF.
    for report in (preview, output):
        assert annotation.replace("\r\n", "\n") in report.replace("\r\n", "\n")
    assert "missing draft/target.json" in recipe("release-publish", TAG, success=False)
    assert acceptance.read_bytes() == (state / "revalidated.json").read_bytes() == original
