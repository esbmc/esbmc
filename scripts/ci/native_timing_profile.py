"""Validate and merge per-test timing evidence for native regressions."""

import argparse
import json
import math
import os


class ProfileError(Exception):
    """Timing evidence cannot be used to balance a current inventory."""


def merge_reports(paths):
    """Return stable per-test weights from complete timing reports."""
    times = {}
    sources = {}
    for path in paths:
        with open(path, encoding="utf-8") as stream:
            report = json.load(stream)
        if report.get("errors"):
            raise ProfileError(f"timing evidence has errors: {path}")
        for test in report.get("tests", []):
            name = test.get("name")
            value = test.get("time")
            if not name or name in times:
                raise ProfileError(f"duplicate or missing test in timing evidence: {name!r}")
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ProfileError(f"invalid duration for {name!r}")
            times[name] = float(value)
            sources[name] = os.path.basename(path)
    if not times:
        raise ProfileError("timing evidence is empty")
    return {"schema_version": 1, "times": dict(sorted(times.items())), "sources": sources}


def load(path):
    with open(path, encoding="utf-8") as stream:
        profile = json.load(stream)
    times = profile.get("times")
    if not isinstance(times, dict):
        raise ProfileError("profile has no times object")
    for name, value in times.items():
        if not isinstance(name, str) or not isinstance(value, (int, float)):
            raise ProfileError(f"invalid profile entry: {name!r}")
        if not math.isfinite(value) or value < 0:
            raise ProfileError(f"invalid profile duration for {name!r}")
    return {name: float(value) for name, value in times.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("reports", nargs="+")
    args = parser.parse_args(argv)
    profile = merge_reports(args.reports)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(profile, stream, indent=1, sort_keys=True)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
