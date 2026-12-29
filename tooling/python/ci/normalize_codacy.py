"""Repair legacy Codacy rule indices before the shared SARIF splitter runs."""

import json
import sys
from pathlib import Path
from typing import Never

from research_repo_tools.evidence import deterministic_json
from research_repo_tools.files import replace_many


def reject_constant(token: str) -> Never:
    """Reject invalid JSON even when a later key would overwrite the value."""
    raise ValueError(f"Invalid JSON constant: {token}")


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject repeated fields at any depth before one can replace a result."""
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _repair_indices(indices: dict[str, int], results: list[dict[str, object]]) -> None:
    """Codacy CLI #569 appends a second rule table whose indices restart at zero."""
    corrections: list[tuple[dict[str, object], int]] = []
    offset = None
    last_unshifted = -1
    for result in results:
        old = result.get("ruleIndex")
        name = result.get("ruleId")
        if type(old) is not int or not isinstance(name, str) or not name.strip():
            continue
        index = indices.get(name)
        if old == -1 and index is None:
            del result["ruleIndex"]
        elif old == index:
            last_unshifted = max(last_unshifted, old)
        elif index is not None:
            if old < 0 or old > index or (offset is not None and offset != index - old):
                return  # Leave the conflict for RRT's strict identity check.
            offset = index - old
            corrections.append((result, index))

    if offset is not None and offset > last_unshifted:
        for result, index in corrections:
            result["ruleIndex"] = index


def normalize(source: Path, destination: Path) -> None:
    """Correct only known legacy indices and preserve other findings for validation."""
    document = json.loads(source.read_text(encoding="utf-8"), parse_constant=reject_constant, object_pairs_hook=unique_object)
    for run in document["runs"]:
        driver = run["tool"]["driver"]
        if driver["name"] != "Opengrep (reported by Codacy)":
            continue
        indices = {rule["id"]: index for index, rule in enumerate(driver.get("rules", []))}
        _repair_indices(indices, run.get("results", []))
    replace_many({destination: deterministic_json(document)})


if __name__ == "__main__":
    normalize(Path(sys.argv[1]), Path(sys.argv[2]))
