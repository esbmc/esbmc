"""Build reproducible native timing profiles from complete CI artifacts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import zipfile

from ci_results import file_digest

SCHEMA_VERSION = 1
LAYOUTS = ({"cpp", "c-and-tools"}, {f"native-{i}" for i in range(1, 5)})


class ProfileError(Exception):
    """Timing evidence cannot be used to balance the current inventory."""


def read_json(path):
    """Load an evidence object with a contextual diagnostic on invalid input."""
    try:
        with open(path, encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, ValueError) as error:
        raise ProfileError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise ProfileError(f"expected a JSON object: {path}")
    return value


def _duration(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _metadata(metadata, executors):
    required = ("run_id", "run_attempt", "checkout_sha", "head_sha", "ctest", "configuration",
                "created_at")
    if any(not isinstance(metadata.get(key), str) or not metadata[key] for key in required):
        raise ProfileError("missing profile provenance")
    if not re.fullmatch(r"[0-9a-f]{40}", metadata["checkout_sha"]):
        raise ProfileError("invalid checkout SHA")
    artifacts = metadata.get("artifacts", [])
    if not isinstance(artifacts, list) or any(not isinstance(a, dict) for a in artifacts):
        raise ProfileError("invalid artifact provenance")
    expected = {f"linux-result-{name}-{metadata['run_attempt']}" for name in executors}
    if len(artifacts) != len(expected) or {a.get("name") for a in artifacts} != expected:
        raise ProfileError("artifact set does not match native executors")
    for artifact in artifacts:
        _artifact_metadata(artifact, metadata)


def _artifact_metadata(artifact, metadata):
    run = artifact.get("workflow_run", {})
    if not isinstance(run, dict) or not isinstance(artifact.get("digest"), str):
        raise ProfileError("invalid artifact identity")
    if str(run.get("id")) != metadata["run_id"] or run.get("head_sha") != metadata["head_sha"]:
        raise ProfileError("artifact provenance differs from the selected run/SHA")
    if not artifact.get("id") or not _digest(artifact["digest"].removeprefix("sha256:")):
        raise ProfileError("artifact has no identity or digest")


def _check_report(report, plan, metadata):
    executor = report.get("executor")
    if executor not in plan["executors"] or report.get("plan_digest") != plan["digest"]:
        raise ProfileError("report does not match the producer plan")
    if (str(report.get("run_id")) != metadata["run_id"]
            or str(report.get("run_attempt")) != metadata["run_attempt"]):
        raise ProfileError("report belongs to another run or attempt")
    if report.get("exit_code") != 0 or report.get("problems") != []:
        raise ProfileError("report is not a complete successful run")
    if report.get("metrics", {}).get("oom_kills", 0) > 0:
        raise ProfileError("report recorded OOM kills")
    expected = plan["executors"][executor]
    outcomes = report.get("outcomes", {})
    if report.get("expected") != len(expected) or set(outcomes) != set(expected):
        raise ProfileError("report inventory differs from producer plan")
    if any(value not in ("passed", "skipped") for value in outcomes.values()):
        raise ProfileError("report contains failed or not-run tests")
    if not _digest(report.get("bundle_sha256")):
        raise ProfileError("report has no bundle digest")
    return executor


def _timings(timing, report):
    if timing.get("errors") != [] or not isinstance(timing.get("tests"), list):
        raise ProfileError("timing evidence has errors or no tests")
    times, skipped, seen = {}, [], set()
    outcomes = report["outcomes"]
    for test in timing["tests"]:
        name, value, result = test.get("name"), test.get("time"), test.get("result")
        if not isinstance(name, str) or name not in outcomes or name in seen:
            raise ProfileError(f"duplicate or unexpected timing name: {name!r}")
        seen.add(name)
        if not _duration(value):
            raise ProfileError(f"invalid duration for {name!r}")
        if result == "skipped" and outcomes[name] == "skipped":
            skipped.append(name)
        elif result in ("passed", "accepted-timeout") and outcomes[name] == "passed":
            times[name] = float(value)
        else:
            raise ProfileError(f"timing result disagrees with report: {name!r}")
    if seen != set(outcomes):
        raise ProfileError("timing evidence is incomplete")
    return times, skipped


def _coverage(times, skipped):
    names = sorted(list(times) + skipped)
    if len(names) != len(set(names)):
        raise ProfileError("profile repeats measured/skipped names")
    return {
        "measured": len(times),
        "skipped": len(skipped),
        "names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest()
    }


def _source_names(plan):
    body = {key: value for key, value in plan.items() if key != "digest"}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    if plan.get("digest") != digest:
        raise ProfileError("producer plan digest is invalid")
    executors = set(plan["executors"]).intersection(set().union(*LAYOUTS))
    if executors not in LAYOUTS:
        raise ProfileError("producer plan mixes native layouts")
    selected = [name for executor in executors for name in plan["executors"][executor]]
    if len(selected) != len(set(selected)):
        raise ProfileError("producer plan repeats native names")
    return set(selected)


def _verify_archives(directories, metadata, archives_dir):
    if archives_dir is None:
        raise ProfileError("source artifact ZIPs are required")
    records = {
        read_json(Path(directory) / "report.json")["executor"]: Path(directory)
        for directory in directories
    }
    for artifact in metadata["artifacts"]:
        executor = artifact["name"].removeprefix("linux-result-").rsplit("-", 1)[0]
        path = Path(archives_dir) / f"{artifact['id']}.zip"
        if file_digest(path) != artifact["digest"].removeprefix("sha256:"):
            raise ProfileError(f"artifact ZIP digest mismatch: {artifact['id']}")
        with zipfile.ZipFile(path) as archive:
            for filename in ("report.json", "timing.json"):
                candidates = [
                    name for name in archive.namelist() if name.rsplit("/", 1)[-1] == filename
                ]
                if len(candidates) != 1 or archive.read(
                        candidates[0]) != (records[executor] / filename).read_bytes():
                    raise ProfileError(
                        f"evidence differs from artifact {artifact['id']}: {filename}")


def _verify_bundle(path, metadata, bundle_digest, plan):
    if path is None or file_digest(path) != bundle_digest:
        raise ProfileError("producer bundle digest mismatch")
    result = subprocess.run(["tar", "-I", "zstd", "-xOf",
                             str(path), "ci-bundle/metadata.json"],
                            check=True,
                            capture_output=True,
                            text=True)
    source = json.loads(result.stdout)
    expected = {
        "checkout_sha": metadata["checkout_sha"],
        "plan_digest": plan["digest"],
        "ctest": "ctest version " + metadata["ctest"],
        "run_id": metadata["run_id"],
        "run_attempt": metadata["run_attempt"]
    }
    if any(str(source.get(key)) != str(value) for key, value in expected.items()):
        raise ProfileError("producer bundle metadata differs from profile provenance")


def build_profile(plan, directories, metadata, archives_dir=None, bundle_path=None):
    """Bind complete timing/report pairs to their producer plan and artifacts."""
    selected = _source_names(plan)
    times, skipped, bundles, executors = {}, [], set(), set()
    for directory in sorted(directories):
        report = read_json(Path(directory) / "report.json")
        executor = _check_report(report, plan, metadata)
        if executor in executors:
            raise ProfileError(f"duplicate executor: {executor}")
        executors.add(executor)
        measured, excluded = _timings(read_json(Path(directory) / "timing.json"), report)
        if set(times).intersection(measured) or set(skipped).intersection(measured):
            raise ProfileError("timing evidence repeats tests across executors")
        times.update(measured)
        skipped.extend(excluded)
        bundles.add(report["bundle_sha256"])
    if executors not in LAYOUTS or len(bundles) != 1 or not times:
        raise ProfileError("incomplete native layout or conflicting bundle identity")
    if set(times).union(skipped) != selected:
        raise ProfileError("timing evidence does not cover the producer native inventory")
    _metadata(metadata, executors)
    _verify_archives(directories, metadata, archives_dir)
    _verify_bundle(bundle_path, metadata, next(iter(bundles)), plan)
    return {
        "schema_version":
        SCHEMA_VERSION,
        "units":
        "seconds",
        "times":
        dict(sorted(times.items())),
        "skipped":
        sorted(skipped),
        "coverage":
        _coverage(times, skipped),
        "provenance":
        dict(metadata,
             plan_digest=plan["digest"],
             bundle_sha256=next(iter(bundles)),
             executors=sorted(executors))
    }


def _profile_weights(profile):
    times = profile.get("times")
    if not isinstance(times, dict) or not times:
        raise ProfileError("profile has no timing evidence")
    for name, value in times.items():
        if not isinstance(name, str) or not name or not _duration(value):
            raise ProfileError(f"invalid profile entry: {name!r}")
    if not any(times.values()):
        raise ProfileError("profile has no positive durations")
    skipped = profile.get("skipped")
    if not isinstance(skipped, list) or any(not isinstance(name, str) for name in skipped):
        raise ProfileError("invalid skipped profile entries")
    if profile.get("coverage") != _coverage(times, skipped):
        raise ProfileError("profile coverage is incomplete")
    return {name: float(value) for name, value in times.items()}


def _profile_provenance(profile):
    provenance = profile.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ProfileError("invalid profile provenance")
    executor_names = provenance.get("executors", [])
    if not isinstance(executor_names, list) or any(not isinstance(name, str)
                                                   for name in executor_names):
        raise ProfileError("invalid profile executor names")
    executors = set(executor_names)
    if executors not in LAYOUTS:
        raise ProfileError("profile has no complete source layout")
    _metadata(provenance, executors)
    if not _digest(provenance.get("plan_digest")) or not _digest(provenance.get("bundle_sha256")):
        raise ProfileError("profile is missing producer plan/bundle identities")


def load(path):
    """Read measured weights from a versioned profile with source provenance."""
    profile = read_json(path)
    version = profile.get("schema_version")
    if (not isinstance(version, int) or isinstance(version, bool) or version != SCHEMA_VERSION
            or profile.get("units") != "seconds"):
        raise ProfileError("unsupported profile schema or units")
    weights = _profile_weights(profile)
    _profile_provenance(profile)
    return weights


def weights_for(names, times):
    """Resolve current names, using suite/global maxima for unknown durations."""
    maxima = {}
    for name, value in times.items():
        suite = name.rsplit("/", 1)[0]
        maxima[suite] = max(maxima.get(suite, 0), value)
    global_maximum = max(times.values())
    weights, missing = {}, []
    for name in names:
        value = times.get(name, 0)
        if value <= 0:
            value = maxima.get(name.rsplit("/", 1)[0]) or global_maximum
            missing.append(name)
        weights[name] = value
    return weights, missing


def main(argv=None):
    """Generate a profile without requiring network access or a solver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--archives-dir", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("directories", nargs="+")
    args = parser.parse_args(argv)
    try:
        profile = build_profile(read_json(args.plan), args.directories, read_json(args.metadata),
                                args.archives_dir, args.bundle)
        Path(args.out).write_text(json.dumps(profile, indent=1, sort_keys=True) + "\n",
                                  encoding="utf-8")
    except (ProfileError, OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError,
            zipfile.BadZipFile) as error:
        print(f"profile error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
