"""Console entry points for the offline release-controller fixture."""

import os
import subprocess
import sys
from pathlib import Path


def uv_main() -> int:
    """Replay the isolated controller command using the local interpreter."""
    args = sys.argv[1:]
    if args == ["--version"]:
        if (probe := os.environ.get("RUNTIME_PROBE")) is not None:
            Path(probe).touch()
        print("uv " + os.environ["TEST_UV_VERSION"])
        return 0
    if args[0] != "run":
        raise AssertionError(args[0])
    if "python" in args:
        command = args[args.index("python") + 1 :]
        # The bootstrap also carries the controller argv after its own Python command.
        if "--active" in args[: args.index("python")]:
            if command[:3] != ["-I", "-m", "research_repo_tools"]:
                raise AssertionError(command[:3])
            os.environ["RUNTIME_PROBE"] = str(Path(os.environ["RRT_RELEASE_ACQUISITION"]) / "runtime-probe")
            command = ["-I", os.environ["PROVIDER"], "controller", *command[3:]]
    else:
        if args[-3:] != ["research-repo-tools", "release", "cargo-fetch"]:
            raise AssertionError(args[-3:])
        command = ["-I", os.environ["PROVIDER"], "fetch", *args[-2:]]
    return subprocess.run(  # noqa: S603 - isolated fixture interpreter and arguments from the test
        [os.environ["TEST_INTERPRETER"], *command], check=False
    ).returncode


def gh_main() -> None:
    """Reject any attempt to contact a remote provider."""
    msg = "Unexpected remote operation"
    raise AssertionError(msg)
