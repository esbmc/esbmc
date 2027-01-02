"""Judge the jobs and reports of one workflow run.

A report only counts when its job succeeded in the run's latest attempt and
it carries the producer's plan digest and bundle digest: a green report from
an older attempt or another build never stands in for the current one.
"""

import json
import os
import re

_RESULT_DIR = re.compile(r"^linux-result-(?P<executor>.+)-(?P<attempt>\d+)$")
REQUIRED_JOBS = ("changes", "linux-build", "linux-regression", "cpython-check", "ci-helpers")
RUST_SCOPE_JOBS = ("changes", "rust-frontend", "ci-helpers")


def job_problems(needs, required):
    """Required jobs that did not succeed; `needs` is the toJSON(needs) context."""
    problems = []
    for job in required:
        result = needs.get(job, {}).get("result", "missing")
        if result != "success":
            problems.append(f"job {job} is {result}")
    return problems


def latest_reports(results_dir):
    """Read only each executor's newest artifact, even if it has no report."""
    latest = {}
    for entry in sorted(os.listdir(results_dir)):
        match = _RESULT_DIR.match(entry)
        if not match:
            continue
        attempt = int(match["attempt"])
        executor = match["executor"]
        previous = latest.get(executor)
        if previous is None or previous[0] < attempt:
            latest[executor] = (attempt, entry)
    reports = {}
    for executor, (_, entry) in latest.items():
        for root, _, files in os.walk(os.path.join(results_dir, entry)):
            if "report.json" in files:
                with open(os.path.join(root, "report.json"), encoding="utf-8") as fp:
                    report = json.load(fp)
                reports[executor] = report
    return reports


def report_problems(reports, executors, plan_digest, bundle_sha256):
    """Missing reports, reports of another build, and the problems reports hold."""
    problems = []
    for executor in executors:
        report = reports.get(executor)
        if report is None:
            problems.append(f"{executor} published no report")
            continue
        if report["plan_digest"] != plan_digest:
            problems.append(f"{executor} ran plan {report['plan_digest']}, not {plan_digest}")
        if bundle_sha256 and report.get("bundle_sha256") != bundle_sha256:
            problems.append(f"{executor} ran bundle {report.get('bundle_sha256')}, "
                            f"not {bundle_sha256}")
        if report.get("metrics", {}).get("oom_kills", 0) > 0:
            problems.append(f"{executor}: cgroup recorded OOM kills")
        problems += [f"{executor}: {p}" for p in report["problems"]]
    return problems


def timing_table(reports):
    """Present observed executor costs separately from planned native weights."""
    rows = [
        "| executor | tests | CTest seconds | max sampled memory (MiB) | oom kills |",
        "|---|---|---|---|---|"
    ]
    for executor in sorted(reports):
        metrics = reports[executor].get("metrics", {})
        memory = metrics.get("memory_max_sampled")
        rows.append(f"| {executor} | {reports[executor]['expected']} | "
                    f"{metrics.get('seconds', 'n/a')} | "
                    f"{round(memory / 2**20) if memory else 'n/a'} | "
                    f"{metrics.get('oom_kills', 'n/a')} |")
    rows.extend(_native_timing_rows(reports))
    return "\n".join(rows)


def _native_timing_rows(reports):
    native = {name: report for name, report in reports.items() if name.startswith("native-")}
    if not native:
        return []
    measured = [(report.get("metrics", {}).get("seconds"), name) for name, report in native.items()]
    measured = [(seconds, name) for seconds, name in measured if isinstance(seconds, (int, float))]
    critical = f"{max(measured)[1]} ({max(measured)[0]:.3f}s)" if measured else "n/a"
    rows = [
        "", f"Native critical path (CTest only): {critical}. Queue/setup/download: n/a.", "",
        "| executor | Predicted test sum (s) | Observed test sum (s) | "
        "Largest test (s) | skips | fallback | profile |", "|---|---|---|---|---|---|---|"
    ]
    for name, report in sorted(native.items()):
        timing, estimate = report.get("timing", {}), report.get("native_estimate", {})
        rows.append(f"| {name} | {estimate.get('sum_seconds', 'n/a')} | "
                    f"{timing.get('sum', 'n/a')} | {timing.get('max', 'n/a')} | "
                    f"{timing.get('skipped', 'n/a')} | {estimate.get('fallback_count', 'n/a')} | "
                    f"{estimate.get('source', 'n/a')} |")
    return rows
