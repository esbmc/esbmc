#!/usr/bin/env python3
"""Split a CTest selection into shards balanced by measured durations.

  regression_shards.py plan --inventory inventory.json \\
      --weights scripts/ci/numpy_test_weights.json --count 2 --out plan/
  regression_shards.py check --inventory inventory.json --list plan/shard-1.txt
  regression_shards.py aggregate evidence/shard-1 evidence/shard-2
  regression_shards.py weights --out weights.json run-1.json run-2.json ...

plan reads the selection's inventory (ctest --show-only=json-v1) and assigns
its tests to `count` shards with LPT: the largest weight first, onto the
least loaded shard, ties broken by name and shard index, so every job of a
revision computes the same plan from the same inventory and weights. A test
the weights do not know gets their median and is listed under "unweighted".
Tests tied by fixtures, DEPENDS or RESOURCE_LOCK land in one shard; a
dependency outside the selection, or a shard left empty, is an error.

check fails on a name the inventory does not have (ctest --tests-from-file
skips it silently) or a repeated one.

weights takes each test's median duration over the --json reports of
comparable runs, as the snapshot plan reads.

aggregate reads the shards' published evidence (plan.json and the run's
junit.xml, in directories named shard-<n>) and lists what is wrong: a shard
missing, without its JUnit file or with another plan, or a planned test that
did not run there (a skip included: the selection has no test that may skip,
so one means a capability was lost).
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from xml.etree import ElementTree


class PlanError(Exception):
    pass


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_inventory(path):
    with open(path, encoding="utf-8") as f:
        tests = json.load(f)["tests"]
    by_name = {}
    for test in tests:
        if test["name"] in by_name:
            raise PlanError("duplicate inventory name: " + test["name"])
        by_name[test["name"]] = test
    contract = [[t["name"], t.get("command"), t.get("properties")]
                for t in sorted(tests, key=lambda t: t["name"])]
    return {"tests": by_name, "hash": _digest(contract)}


def _properties(test):
    return {p["name"]: p["value"] for p in test.get("properties", [])}


def _groups(tests):
    """Tests that must share a shard, as lists of names."""
    parent = {name: name for name in tests}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    owners = {}
    for name, test in tests.items():
        props = _properties(test)
        for dependency in props.get("DEPENDS", []):
            if dependency not in tests:
                raise PlanError(
                    f"{name} depends on {dependency}, outside the selection")
            parent[find(name)] = find(dependency)
        for key in ("FIXTURES_SETUP", "FIXTURES_CLEANUP", "FIXTURES_REQUIRED",
                    "RESOURCE_LOCK"):
            for resource in props.get(key, []):
                tag = (key.startswith("FIXTURES"), resource)
                if tag in owners:
                    parent[find(name)] = find(owners[tag])
                owners[tag] = name
    groups = {}
    for name in sorted(tests):
        groups.setdefault(find(name), []).append(name)
    return list(groups.values())


def _used_weights(tests, snapshot):
    """Each test's load, and the names the snapshot does not know."""
    known = [snapshot[n] for n in tests if n in snapshot]
    fallback = statistics.median(known) if known else 1
    used = {name: snapshot.get(name, fallback) *
            _properties(tests[name]).get("PROCESSORS", 1)
            for name in sorted(tests)}
    return used, [name for name in used if name not in snapshot]


def _assign(groups, used, count):
    """The groups spread over `count` shards with LPT, and the loads."""
    shards, loads = [[] for _ in range(count)], [0] * count
    for group in sorted(groups,
                        key=lambda g: (-sum(used[n] for n in g), g[0])):
        target = min(range(count), key=lambda i: (loads[i], i))
        shards[target].extend(group)
        loads[target] += sum(used[n] for n in group)
    return shards, loads


def plan(inventory, weights, count):
    used, unweighted = _used_weights(inventory["tests"], weights)
    shards, loads = _assign(_groups(inventory["tests"]), used, count)
    for index, shard in enumerate(shards, 1):
        if not shard:
            raise PlanError(f"shard {index} is empty")
    result = {
        "count": count,
        "inventory_hash": inventory["hash"],
        "weights": used,
        "unweighted": unweighted,
        "shards": [sorted(shard) for shard in shards],
        "loads": loads,
    }
    result["plan_hash"] = _digest(result)
    return result


def weights(report_paths):
    """Each test's median duration over the timing reports of comparable runs
    (regression_timing_report.py --json). A report whose evidence did not add
    up is refused rather than averaged in."""
    durations = {}
    for path in report_paths:
        with open(path, encoding="utf-8") as f:
            report = json.load(f)
        if report["errors"]:
            raise PlanError(path + ": " + "; ".join(report["errors"]))
        for test in report["tests"]:
            durations.setdefault(test["name"], []).append(test["time"])
    return {name: statistics.median(times)
            for name, times in sorted(durations.items())}


def write_plan(result, directory):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "plan.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    for index, shard in enumerate(result["shards"], 1):
        with open(os.path.join(directory, f"shard-{index}.txt"), "w",
                  encoding="utf-8") as f:
            f.write("".join(name + "\n" for name in shard))


def check_list(inventory, path):
    with open(path, encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    unknown = [n for n in names if n not in inventory["tests"]]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if unknown or repeated:
        raise PlanError("; ".join(
            ["unknown test: " + n for n in unknown] +
            ["repeated test: " + n for n in repeated]))
    return names


def _ran(junit):
    """The tests a JUnit file shows as run (passed or failed)."""
    return {case.get("name") for case in ElementTree.parse(junit).getroot()
            .iter("testcase") if case.get("status") in ("run", "fail")}


def aggregate(directories):
    errors, plans = [], {}
    for directory in directories:
        match = re.fullmatch(r"shard-(\d+)",
                             os.path.basename(os.path.normpath(directory)))
        if not match:
            errors.append("not a shard directory: " + directory)
            continue
        try:
            with open(os.path.join(directory, "plan.json"),
                      encoding="utf-8") as f:
                plans[int(match.group(1))] = (json.load(f), directory)
        except OSError:
            errors.append(f"shard {match.group(1)} has no plan.json")
    if not plans:
        return errors + ["no shard evidence"]
    reference = plans[min(plans)][0]
    for index in range(1, reference["count"] + 1):
        if index not in plans:
            errors.append(f"missing shard {index}")
    for index, (shard_plan, directory) in sorted(plans.items()):
        if shard_plan["plan_hash"] != reference["plan_hash"]:
            errors.append(f"shard {index} ran another plan")
            continue
        junit = os.path.join(directory, "junit.xml")
        if not os.path.exists(junit):
            errors.append(f"shard {index} has no junit.xml")
            continue
        ran = _ran(junit)
        planned = reference["shards"][index - 1]
        errors += [f"shard {index} did not run {name}"
                   for name in planned if name not in ran]
        errors += [f"shard {index} ran unplanned {name}"
                   for name in sorted(ran - set(planned))]
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--inventory", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--inventory", required=True)
    c.add_argument("--list", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("shards", nargs="+")
    w = sub.add_parser("weights")
    w.add_argument("--out", required=True)
    w.add_argument("reports", nargs="+")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            with open(args.weights, encoding="utf-8") as f:
                snapshot = json.load(f)
            result = plan(load_inventory(args.inventory), snapshot, args.count)
            write_plan(result, args.out)
            print(f"plan {result['plan_hash'][:12]} "
                  f"loads {[round(x) for x in result['loads']]} "
                  f"unweighted {len(result['unweighted'])}")
        elif args.command == "weights":
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({n: round(t, 3) for n, t in weights(args.reports).items()},
                          f, indent=0, sort_keys=True)
                f.write("\n")
        elif args.command == "check":
            names = check_list(load_inventory(args.inventory), args.list)
            print(f"{len(names)} tests, all in the inventory")
        else:
            errors = aggregate(args.shards)
            for error in errors:
                print("error: " + error, file=sys.stderr)
            if errors:
                return 1
            print("all shards complete")
    except PlanError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
