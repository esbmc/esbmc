"""CTest selections of the Linux PR regression, and partition validation.

The PR baseline is `ctest -LE python-intensive`. The producer runs tests
without the `regression` label. Regression tests are split into fixed Python
modules and four deterministic native shards. Native shards use an LPT plan
from measured per-test timings when available, with a unit-weight fallback
for tests without timing evidence. The `python` scope, for PRs that only change
Python code, keeps the native tests that have a Python file and a C/C++ sample,
in one shard.
"""

import hashlib
import json
import math
import os
import re
import subprocess

import native_timing_profile

# The PR budget of a regression test; regression/CMakeLists.txt defaults to 1200
# and derives the 2x and 3x exceptions and the CTest TIMEOUT from it.
REGRESS_TIMEOUT = "120"
INTENSIVE_LABEL = "python-intensive/"
REGRESSION_LABEL = "regression"
PYTHON_BENCHMARK_LABELS = ("quixbugs/", "humaneval/", "mopsa/", "consensus/", "ai-generated-code/",
                           "python-coverage/", "python-contracts/", "typeevalpy/")
NATIVE_EXCLUSION = ("^(numpy/|python/|quixbugs/|humaneval/|mopsa/|consensus/|"
                    "ai-generated-code/|python-coverage/|python-contracts/|typeevalpy/|"
                    "python-intensive/)$")

# Properties that make a test depend on another one or on a shared resource;
# striping assumes every test runs on its own, so any of them needs a review.
UNSUPPORTED_PROPERTIES = frozenset({
    "DEPENDS", "FIXTURES_CLEANUP", "FIXTURES_REQUIRED", "FIXTURES_SETUP", "PROCESSORS",
    "RESOURCE_LOCK", "RUN_SERIAL"
})

_LABEL_SYNTAX = re.compile(r"^[A-Za-z0-9_./-]+$")


class SelectionError(Exception):
    """The selected tests cannot safely represent the PR regression."""


def anchored(labels):
    """One CTest regex matching exactly these labels.

    Several -LE options are ANDed by CTest, so alternatives must share one
    regex. The labels hold no regex metacharacters, which is checked here.
    """
    for label in labels:
        if not _LABEL_SYNTAX.match(label):
            raise SelectionError(f"label {label!r} has characters a CTest regex would read")
    return "^(" + "|".join(labels) + ")$"


# (module, regex of its suite labels, shards). Native tests use NATIVE_EXCLUSION.
MODULES = (
    ("numpy", anchored(["numpy/"]), 1),
    ("python", anchored(["python/"]), 3),
    ("python-benchmarks", anchored(PYTHON_BENCHMARK_LABELS), 1),
)

NATIVE_SHARD_COUNT = 4
NATIVE_PREFIX = "native-"
# The Python frontend registers files and links model bodies in C/C++ runs too.
PYTHON_SCOPE_SAMPLE = frozenset({"cbmc/", "cstd/", "esbmc-cpp20/cpp/"})
SCOPE_SHARDS = {"all": NATIVE_SHARD_COUNT, "python": 1}
FALLBACK_WEIGHT = 1.0
DEFAULT_TIMING_PROFILE = os.path.join(os.path.dirname(__file__), "native-timing-profile.json")


def _module_args(regex):
    if regex is not None:
        return ["-L", regex, "-LE", anchored([INTENSIVE_LABEL])]
    return ["-L", anchored([REGRESSION_LABEL]), "-LE", NATIVE_EXCLUSION]


def _shard_args():
    """executor -> CTest options, one executor per shard of each module."""
    table = {}
    for name, regex, shards in MODULES:
        args = _module_args(regex)
        if shards == 1:
            table[name] = args
            continue
        for i in range(1, shards + 1):
            table[f"{name}-{i}"] = args + ["-I", f"{i},,{shards}"]
    return table


def shard_executors(scope="all"):
    """The executors shared by the producer matrix and summary gate."""
    return list(_shard_args()) + native_executors()[:SCOPE_SHARDS[scope]]


def in_python_scope(test):
    """Whether a native test is sampled or may read Python; unknown commands count."""
    labels = properties(test).get("LABELS", [])
    if "libcxx" in labels:
        return False
    if PYTHON_SCOPE_SAMPLE.intersection(labels):
        return True
    options = dict(arg.split("=", 1) for arg in test.get("command", []) if "=" in arg)
    if "--regression" not in options or "--file" not in options:
        return True
    case = os.path.join(options["--regression"], options["--file"])
    return not os.path.isdir(case) or any(
        name.endswith(".py") for _, _, files in os.walk(case) for name in files)


def native_executors():
    """Stable names of the native regression consumers."""
    return [f"{NATIVE_PREFIX}{index}" for index in range(1, NATIVE_SHARD_COUNT + 1)]


def balance_tests(weights, shard_count=NATIVE_SHARD_COUNT):
    """Distribute names with LPT; zero or missing weights use the fallback."""
    if shard_count < 1:
        raise SelectionError("shard count must be positive")
    parts = {f"{NATIVE_PREFIX}{index}": [] for index in range(1, shard_count + 1)}
    loads = {name: 0.0 for name in parts}
    if any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
            for value in weights.values()):
        raise SelectionError("native weights must be finite non-negative durations")
    ordered = sorted(weights.items(), key=lambda item: (-(item[1] or FALLBACK_WEIGHT), item[0]))
    for name, value in ordered:
        weight = value or FALLBACK_WEIGHT
        target = min(parts, key=lambda shard: (loads[shard], shard))
        parts[target].append(name)
        loads[target] += weight
    return parts


def _timing_weights(names, bootstrap=False):
    if bootstrap:
        return {name: FALLBACK_WEIGHT for name in names}, list(names), "bootstrap-unit-weights"
    path = os.environ.get("NATIVE_TIMING_PROFILE", DEFAULT_TIMING_PROFILE)
    weights = native_timing_profile.load(path)
    resolved, missing = native_timing_profile.weights_for(names, weights)
    return resolved, missing, os.path.basename(path)


def selection_args(executor, plan=None, build_dir=None):
    """The CTest options that select one executor's tests."""
    if executor == "baseline-pr":
        return ["-LE", anchored([INTENSIVE_LABEL])]
    if executor == "producer":
        return ["-LE", anchored([REGRESSION_LABEL])]
    if executor in native_executors():
        if plan is None or build_dir is None:
            raise SelectionError("native selection requires the producer plan and build directory")
        path = checked_shard_file(executor, plan, build_dir)
        if ctest_supports_test_files():
            return ["--tests-from-file", path]
        names = plan["executors"][executor]
        return ["-R", "^(" + "|".join(re.escape(name) for name in names) + ")$"]
    table = _shard_args()
    if executor not in table:
        raise SelectionError(f"unknown executor {executor!r}")
    return table[executor]


def checked_shard_file(executor, plan, build_dir):
    """Reject list corruption even when CTest would ignore or deduplicate it."""
    relative = plan["shard_files"][executor]
    if relative != os.path.join("ci-shards", executor + ".txt"):
        raise SelectionError(f"unexpected native list path: {relative!r}")
    path = os.path.abspath(os.path.join(build_dir, relative))
    try:
        with open(path, encoding="utf-8") as stream:
            names = stream.read().splitlines()
    except OSError as error:
        raise SelectionError(f"cannot read native list {path}: {error}") from error
    if not names or any(not name for name in names) or len(names) != len(set(names)):
        raise SelectionError(f"empty or duplicate names in {path}")
    if set(names) != set(plan["executors"][executor]):
        raise SelectionError(f"native list differs from the producer plan: {executor}")
    return path


def show_only(build_dir, args):
    """The tests CTest selects with `args`, as its json-v1 entries."""
    completed = subprocess.run(
        ["ctest", "--test-dir", str(build_dir), "--show-only=json-v1", *args],
        check=True,
        capture_output=True,
        text=True)
    return json.loads(completed.stdout)["tests"]


def ctest_supports_test_files():
    """Check the actual local CTest interface before choosing exact selection."""
    output = subprocess.run(["ctest", "--help"], capture_output=True, text=True, check=True).stdout
    return "--tests-from-file" in output


def properties(test):
    """Return the named properties from one json-v1 inventory entry."""
    return {p["name"]: p["value"] for p in test.get("properties", [])}


def test_record(test):
    """The parts of a test that must not change between producer and consumer."""
    props = properties(test)
    return {
        "command": test.get("command", []),
        "labels": props.get("LABELS", []),
        "environment": props.get("ENVIRONMENT", []),
        "timeout": props.get("TIMEOUT"),
        "skip_return_code": props.get("SKIP_RETURN_CODE"),
        "working_directory": props.get("WORKING_DIRECTORY"),
        "resource_groups": props.get("RESOURCE_GROUPS", []),
    }


def _unique_names(tests, what):
    names = [t["name"] for t in tests]
    seen = set()
    duplicates = sorted({n for n in names if n in seen or seen.add(n)})
    if duplicates:
        raise SelectionError(f"{what} repeats test names: {duplicates[:5]}")
    if not names:
        raise SelectionError(f"{what} selects no test")
    return names


def check_inventory(inventory):
    """Fail on what the striping model cannot represent."""
    _unique_names(inventory, "the inventory")
    for test in inventory:
        props = properties(test)
        labels = props.get("LABELS", [])
        if INTENSIVE_LABEL in labels and REGRESSION_LABEL not in labels:
            raise SelectionError(f"{test['name']} is python-intensive without the regression "
                                 "label, so the producer would run it")
        unsupported = UNSUPPORTED_PROPERTIES.intersection(props)
        groups = props.get("RESOURCE_GROUPS", [])
        if groups and not _supported_memory_group(groups):
            unsupported = unsupported.union({"RESOURCE_GROUPS"})
        if unsupported:
            raise SelectionError(
                f"{test['name']} sets {sorted(unsupported)}, which shard striping ignores")


def _supported_memory_group(groups):
    if len(groups) != 1:
        return False
    requirements = groups[0]["requirements"]
    return (len(requirements) == 1 and requirements[0][".type"] == "mem"
            and 1 <= requirements[0]["slots"] <= 8)


def check_partition(baseline, executors, parts):
    """`parts` (executor -> names) must cover `baseline` once, and nothing else."""
    owner = {}
    for executor in parts:
        if not parts[executor]:
            raise SelectionError(f"{executor} selects no test")
        for name in parts[executor]:
            if name in owner:
                raise SelectionError(f"{name} is selected by {owner[name]} and {executor}")
            owner[name] = executor
    missing = sorted(set(baseline) - set(owner))
    extra = sorted(set(owner) - set(baseline))
    if missing or extra:
        raise SelectionError(f"the executors miss {missing[:5]} and add {extra[:5]} "
                             f"({len(missing)} missing, {len(extra)} extra) against "
                             f"{', '.join(executors)}")


def cached_regress_timeout(build_dir):
    """ESBMC_REGRESS_TIMEOUT in the build tree's CMake cache, or None."""
    with open(os.path.join(build_dir, "CMakeCache.txt"), encoding="utf-8") as fp:
        for line in fp:
            key, _, value = line.rstrip("\n").partition("=")
            if key.partition(":")[0] == "ESBMC_REGRESS_TIMEOUT":
                return value
    return None


def _native_plan(build_dir, native_names, shard_count, bootstrap):
    weights, missing, timing_source = _timing_weights(native_names, bootstrap)
    native_parts = balance_tests(weights, shard_count)
    shard_dir = os.path.join(build_dir, "ci-shards")
    os.makedirs(shard_dir, exist_ok=True)
    shard_files = {}
    for executor, names in native_parts.items():
        relative = os.path.join("ci-shards", executor + ".txt")
        with open(os.path.join(build_dir, relative), "w", encoding="utf-8") as stream:
            stream.write("\n".join(names) + "\n")
        shard_files[executor] = relative
    return {
        "executors": native_parts,
        "shard_files": shard_files,
        "timing_source": timing_source,
        "timing_fallback_count": len(missing),
        "native_estimates": {
            executor: {
                "sum_seconds": sum(weights[name] for name in names),
                "max_seconds": max((weights[name] for name in names), default=0),
                "fallback_count": len(set(names).intersection(missing))
            }
            for executor, names in native_parts.items()
        },
    }


def make_plan(build_dir, bootstrap=False, scope="all"):
    """The expected tests of every executor, proven to partition the PR baseline."""
    budget = cached_regress_timeout(build_dir)
    if budget != REGRESS_TIMEOUT:
        raise SelectionError(f"the build has ESBMC_REGRESS_TIMEOUT={budget}, "
                             f"not the PR's {REGRESS_TIMEOUT}")
    inventory = show_only(build_dir, [])
    check_inventory(inventory)
    records = {test["name"]: test_record(test) for test in inventory}
    baseline = _unique_names(show_only(build_dir, selection_args("baseline-pr")), "the baseline")
    native = show_only(build_dir, _module_args(None))
    if scope == "python":
        dropped = {test["name"] for test in native if not in_python_scope(test)}
        native = [test for test in native if test["name"] not in dropped]
        baseline = [name for name in baseline if name not in dropped]
    executors = ["producer", *_shard_args()]
    parts = {
        name: _unique_names(show_only(build_dir, selection_args(name)), name)
        for name in executors
    }
    plan = _native_plan(build_dir, _unique_names(native, "native"), SCOPE_SHARDS[scope], bootstrap)
    parts.update(plan["executors"])
    check_partition(baseline, list(parts), parts)
    plan.update(schema_version=2,
                scope=scope,
                executors=parts,
                tests={name: records[name] for name in baseline})
    plan["digest"] = plan_digest(plan)
    return plan


def plan_digest(plan):
    """Hash the canonical plan body, excluding its own digest field."""
    body = {k: v for k, v in plan.items() if k != "digest"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def check_restored(plan, build_dir, executor):
    """The restored build must select exactly what the producer planned."""
    expected = plan["executors"][executor]
    tests = show_only(build_dir, selection_args(executor, plan, build_dir))
    names = _unique_names(tests, executor)
    if set(names) != set(expected):
        raise SelectionError(f"{executor} selects {len(names)} tests on this runner, "
                             f"{len(expected)} on the producer")
    for test in tests:
        if test_record(test) != plan["tests"][test["name"]]:
            raise SelectionError(f"{test['name']} differs from the producer's inventory")
