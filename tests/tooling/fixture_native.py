"""Offline Criterion fixture with explicit, deterministic acquisition failures."""

import json
import os
import shutil
import sys
from pathlib import Path


def measure(cases: dict[str, int], fault: str) -> None:
    """Write a fresh and saved raw observation per workload."""
    if fault == "count":
        cases[next(iter(cases))] -= 1
    elif fault == "unexpected":
        cases["unexpected"] = 10
    elif fault == "changed-input":
        Path("src/lib.rs").write_text("changed during execution", encoding="utf-8")
    home = Path(os.environ["CRITERION_HOME"])
    estimate = {"point_estimate": 100, "confidence_interval": {"lower_bound": 90, "upper_bound": 110, "confidence_level": 0.95}}
    for index, (case, count) in enumerate(cases.items()):
        destination = home / f"sanitized_{index}" / "new"
        destination.mkdir(parents=True)
        (destination / "benchmark.json").write_text(json.dumps({"full_id": case, "group_id": "workload"}), encoding="utf-8")
        (destination / "estimates.json").write_text(json.dumps({"mean": estimate, "median": estimate}), encoding="utf-8")
        (destination / "sample.json").write_text(json.dumps({"iters": [1] * count, "times": [100] * count}), encoding="utf-8")
        (destination / "tukey.json").write_bytes(b"[1,2,3,4]\r\n")
        saved = destination.with_name("retained")
        shutil.copytree(destination, saved)
        if fault == "saved":
            (saved / "tukey.json").write_bytes(b"[5,6,7,8]")


def main(mode: str) -> None:
    """Run one step with the configuration shipped in this benchmark harness."""
    config = json.loads(Path(__file__).with_suffix(".json").read_bytes())
    marker = str(config["marker"])
    cases = {str(case): int(count) for case, count in config["cases"].items()}
    fault = str(config.get("fault", ""))
    with Path(os.environ["EVENTS"]).open("a", encoding="utf-8", newline="\n") as output:
        output.write(f"{marker}:{mode}\n")
    if mode == "list":
        if fault == "missing":
            cases.pop(next(iter(cases)))
        for case in cases:
            print(f"{case}: benchmark")
    elif mode == "gate":
        if fault == "gate":
            msg = "scientific gate failed"
            raise RuntimeError(msg)
        if marker == "baseline" and Path("benches/baseline_only.py").read_bytes() != b"# original baseline-only harness\n":
            msg = "baseline workload changed"
            raise AssertionError(msg)
    elif mode == "measure":
        measure(cases, fault)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main(sys.argv[1])
