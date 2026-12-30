"""Keep the slow Rust test lane disjoint and complete."""

import json
import subprocess
from unittest.mock import Mock

import pytest

from ci import slow_tests


def test_slow_lane_is_exactly_the_added_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """One mixed binary and a second binary with the same test name require paired selectors."""

    def listing(**suites: list[str]) -> subprocess.CompletedProcess[str]:
        case = {"ignored": False, "filter-match": {"status": "matches"}}
        catalog = {binary: {"testcases": dict.fromkeys(names, case)} for binary, names in suites.items()}
        return subprocess.CompletedProcess([], 0, stdout=json.dumps({"rust-suites": catalog}))

    discover = Mock(
        side_effect=[
            listing(debug=["ordinary"], other=["slow"]),
            listing(debug=["ordinary", "slow"], other=["slow"]),
            listing(debug=["slow"]),
        ]
    )
    execute = Mock(return_value=subprocess.CompletedProcess([], 23))
    monkeypatch.setattr(slow_tests, "run_command", discover)
    monkeypatch.setattr(slow_tests, "run_command_live", execute)
    assert slow_tests.main() == 23
    default, enabled, filtered = (call.args[1] for call in discover.call_args_list)
    assert "slow-tests" not in default
    assert enabled == [*default, "--features", "slow-tests"]
    selector = "(binary_id(=debug) & test(=slow))"
    assert filtered == [*enabled, "-E", selector]
    execute.assert_called_once_with(
        "cargo",
        ["nextest", "run", "--release", "--profile", "slow", "--features", "slow-tests", "-E", selector],
        check=False,
        timeout=None,
    )


def test_slow_lane_rejects_nonfinite_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    listing = subprocess.CompletedProcess([], 0, stdout='{"metadata": NaN, "rust-suites": {}}')
    monkeypatch.setattr(slow_tests, "run_command", Mock(return_value=listing))
    with pytest.raises(ValueError, match="NaN"):
        slow_tests.catalog()


def test_slow_lane_requires_an_additive_catalog() -> None:
    ordinary = {("delaunay", "unit")}
    with pytest.raises(ValueError, match="extend"):
        slow_tests.slow_filter(ordinary, ordinary)
    with pytest.raises(ValueError, match="unit"):
        slow_tests.slow_filter(ordinary, {("delaunay", "slow")})
