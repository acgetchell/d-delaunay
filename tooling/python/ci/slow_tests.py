"""Select Delaunay's additive slow-tests cases from the two release catalogs."""

import json
import re
import subprocess
import sys
from typing import Never

from research_repo_tools.process import run_command, run_command_live

type Case = tuple[str, str]

RELEASE = ("--release", "--profile", "slow")
SLOW = ("--features", "slow-tests")


def reject_constant(token: str) -> Never:
    """Reject nonstandard numeric constants in the nextest catalog."""
    raise ValueError(f"Invalid JSON constant in nextest catalog: {token}")


def catalog(*options: str) -> set[Case]:
    """Use nextest's resolved binary identities, including generated test names."""
    listing = run_command("cargo", ["nextest", "list", *RELEASE, "--message-format", "json", *options], timeout=None)
    suites = json.loads(listing.stdout, parse_constant=reject_constant)["rust-suites"]
    return {
        (binary, name)
        for binary, suite in suites.items()
        for name, test in suite["testcases"].items()
        if not test["ignored"] and test["filter-match"]["status"] == "matches"
    }


def slow_filter(default: set[Case], enabled: set[Case]) -> str:
    """Fail closed if enabling the additive feature drops or adds no runnable cases."""
    if not default or not default < enabled:
        raise ValueError(f"expected slow-tests to extend the default release catalog, missing {sorted(default - enabled)}")
    clauses = []
    for binary, name in sorted(enabled - default):
        if not all(re.fullmatch(r"[\w:.-]+", part) for part in (binary, name)):
            raise ValueError(f"unsupported nextest selector for {binary} {name}")
        clauses.append(f"(binary_id(={binary}) & test(={name}))")
    return " | ".join(clauses)


def main() -> int:
    """Validate the exact selection against nextest before executing it."""
    try:
        default = catalog()
        enabled = catalog(*SLOW)
        selection = (*SLOW, "-E", slow_filter(default, enabled))
        if catalog(*selection) != enabled - default:
            msg = "nextest selection differs from slow-only discovery"
            raise ValueError(msg)
        return run_command_live("cargo", ["nextest", "run", *RELEASE, *selection], check=False, timeout=None).returncode
    except subprocess.CalledProcessError as error:
        print(error.stderr, file=sys.stderr)
        return error.returncode


if __name__ == "__main__":
    sys.exit(main())
