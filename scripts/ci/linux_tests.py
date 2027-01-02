#!/usr/bin/env python3
"""Plan, run and judge the Linux PR regression split into shards.

See docs/ci/linux-regression.md for the jobs that call each command.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from xml.etree import ElementTree

import ci_bundle
import ci_gate
import ci_metrics
import ci_results
import ci_selection
import native_timing_profile
import regression_timing_report


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=1, sort_keys=True)


def _read_json(path):
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


def _identity(bundle_sha256):
    return {
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "bundle_sha256": bundle_sha256,
    }


def cmd_plan(args):
    """Write the current partition and its measured or explicit bootstrap costs."""
    plan = ci_selection.make_plan(args.build_dir, bootstrap=args.bootstrap, scope=args.scope)
    _write_json(args.out, plan)
    print(f"plan {plan['digest']}: " + ", ".join(f"{e}={len(n)}"
                                                 for e, n in plan["executors"].items()))
    return 0


def cmd_probe(args):
    """Record capabilities that consumers must reproduce before running tests."""
    probes = ci_results.probe_capabilities(_read_json(args.plan), ci_results.load_testing_tool())
    _write_json(args.out, probes)
    return 0


def _report(args, plan, junit, exit_code):
    context = ci_results.RunContext(plan, _read_json(args.probes), ci_results.load_testing_tool())
    report = ci_results.run_report(args.executor, plan["executors"][args.executor], junit,
                                   exit_code, context)
    for problem in report["problems"]:
        print(f"::error::{args.executor}: {problem}")
    return report


def cmd_evaluate(args):
    """Judge external JUnit output against the producer's expected test names."""
    report = _report(args, _read_json(args.plan), args.junit, args.exit_code)
    _write_json(args.out, report)
    return 1 if report["problems"] else 0


def cmd_run(args):
    """Run one executor's selection under CTest and judge it."""
    plan = _read_json(args.plan)
    os.makedirs(args.out_dir, exist_ok=True)
    junit = os.path.abspath(os.path.join(args.out_dir, "junit.xml"))
    inventory = os.path.join(args.out_dir, "inventory.json")
    _write_json(
        inventory, {
            "tests":
            ci_selection.show_only(args.build_dir,
                                   ci_selection.selection_args(args.executor, plan, args.build_dir))
        })
    memory = ci_metrics.memory_slots(args.jobs)
    resource_spec = os.path.abspath(os.path.join(args.out_dir, "mem-spec.json"))
    _write_json(resource_spec, {
        "version": {
            "major": 1,
            "minor": 0
        },
        "local": [{
            "mem": [{
                "id": "0",
                "slots": memory
            }]
        }]
    })
    command = [
        "ctest", "--test-dir", args.build_dir,
        *ci_selection.selection_args(args.executor, plan, args.build_dir), "-j",
        str(args.jobs), "--resource-spec-file", resource_spec, "--no-tests=error",
        "--output-on-failure", "--output-junit", junit
    ]
    exit_code, metrics = ci_metrics.measure(command)
    metrics.update(memory_budget_gb=memory, jobs=args.jobs)
    last_test = os.path.join(args.build_dir, "Testing", "Temporary", "LastTest.log")
    if os.path.exists(last_test):
        shutil.copy(last_test, args.out_dir)
    report = _report(args, plan, junit, exit_code)
    timing = _timing_report(args, inventory, junit)
    if timing is not None:
        report["problems"].extend(timing["errors"])
        report["timing"] = timing["summary"]
    if args.executor in plan.get("native_estimates", {}):
        report["native_estimate"] = dict(plan["native_estimates"][args.executor],
                                         source=plan["timing_source"])
    report.update(_identity(args.bundle_sha256), metrics=metrics)
    _write_json(os.path.join(args.out_dir, "report.json"), report)
    return 1 if report["problems"] else 0


def _timing_report(args, inventory, junit):
    if not os.path.exists(junit):
        return None
    try:
        timing = regression_timing_report.build_report(inventory, junit)
    except ElementTree.ParseError:
        # The evaluator already reports incomplete JUnit; keep its report.
        return None
    _write_json(os.path.join(args.out_dir, "timing.json"), timing)
    summary = os.environ.get("GITHUB_STEP_SUMMARY", os.path.join(args.out_dir, "timing.md"))
    with open(summary, "a", encoding="utf-8") as fp:
        fp.write(regression_timing_report.markdown(timing, f"Regression timing ({args.executor})"))
    return timing


def cmd_preflight(args):
    """Refuse to run a shard whose bundle, selection or runtime is not the producer's."""
    plan = _read_json(args.plan)
    if plan["digest"] != args.plan_digest or ci_selection.plan_digest(plan) != plan["digest"]:
        raise ci_selection.SelectionError(
            f"plan {plan['digest']} is not the producer's {args.plan_digest}")
    ci_selection.check_restored(plan, args.build_dir, args.executor)
    ci_results.check_runtime(plan, _read_json(args.probes), ci_results.load_testing_tool())
    count = len(plan["executors"][args.executor])
    print(f"{args.executor}: {count} tests match the producer; "
          f"{_tool_version('ctest')}")
    return 0


def _tool_version(tool):
    return subprocess.run([tool, "--version"], check=True, capture_output=True,
                          text=True).stdout.splitlines()[0]


def cmd_bundle(args):
    """Package one build and publish its identities and complete executor list."""
    plan = _read_json(args.plan)
    metadata = {
        "checkout_sha":
        subprocess.run(["git", "-C", args.workspace, "rev-parse", "HEAD"],
                       check=True,
                       capture_output=True,
                       text=True).stdout.strip(),
        "ctest":
        _tool_version("ctest"),
        "image":
        f"{os.environ.get('ImageOS', '')} {os.environ.get('ImageVersion', '')}".strip(),
        **_identity(None),
    }
    sha256 = ci_bundle.create(args.workspace, args.build_dir, plan, metadata, args.out)
    print(f"bundle {args.out}: sha256 {sha256}, plan {plan['digest']}")
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as fp:
            fp.write(f"bundle-sha256={sha256}\nplan-digest={plan['digest']}\n")
            executors = [name for name in plan["executors"] if name != "producer"]
            if set(executors) != set(ci_selection.shard_executors(plan["scope"])):
                raise ci_selection.SelectionError("bundle executors differ from the summary gate")
            fp.write(f"shard-executors={json.dumps(executors)}\n")
    return 0


def cmd_restore(args):
    """Restore a checked bundle into the producer's absolute workspace path."""
    meta = ci_bundle.restore(args.tar, args.sha256, args.workspace)
    print(f"restored plan {meta['plan_digest']} built at {meta['checkout_sha']}")
    return 0


def _run_problems(args, consumers):
    """Problems of the run's jobs and of the producer's and consumers' reports."""
    reports = ci_gate.latest_reports(args.results_dir)
    problems = ci_gate.job_problems(json.loads(args.needs), args.required.split(","))
    if not args.plan_digest or not args.bundle_sha256:
        problems.append("the producer published no plan digest or bundle digest")
    problems += ci_gate.report_problems(reports, ["producer"], args.plan_digest, args.bundle_sha256)
    problems += ci_gate.report_problems(reports, consumers, args.plan_digest, args.bundle_sha256)
    return reports, problems


def _publish(path, title, body, problems):
    for problem in problems:
        print(f"::error::{problem}")
    verdict = "passed" if not problems else f"failed ({len(problems)} problems)"
    lines = [f"## {title}: {verdict}", "", body, ""] + [f"- {p}" for p in problems[:200]]
    if path:
        with open(path, "a", encoding="utf-8") as fp:
            fp.write("\n".join(lines) + "\n")
    return 1 if problems else 0


def cmd_summary(args):
    """linux-test-summary: the required check of the Linux PR tests."""
    if args.scope == "rust":
        problems = ci_gate.job_problems(json.loads(args.needs), ci_gate.RUST_SCOPE_JOBS)
        return _publish(args.summary, "Linux tests", "Only the Rust frontend changed.", problems)
    args.required = ",".join(ci_gate.REQUIRED_JOBS)
    reports, problems = _run_problems(args, ci_selection.shard_executors(args.scope))
    return _publish(args.summary, "Linux tests", ci_gate.timing_table(reports), problems)


def _add(commands, name, handler, help_text, *options):
    sub = commands.add_parser(name, help=help_text)
    for option in options:
        sub.add_argument(f"--{option}", required=True)
    sub.set_defaults(run=handler)
    return sub


def parser():
    """Define the producer, consumer and summary command interfaces."""
    top = argparse.ArgumentParser(description=__doc__)
    commands = top.add_subparsers(dest="command", required=True)
    plan = _add(commands, "plan", cmd_plan, "write the executors' expected tests", "build-dir",
                "out")
    plan.add_argument("--bootstrap",
                      action="store_true",
                      help="explicitly use unit weights instead of measured timing evidence")
    plan.add_argument("--scope", choices=ci_selection.SCOPE_SHARDS, default="all")
    _add(commands, "probe", cmd_probe, "record the harness's dynamic capabilities", "plan", "out")
    evaluate = _add(commands, "evaluate", cmd_evaluate, "judge a JUnit file and exit code", "plan",
                    "probes", "executor", "junit", "out")
    evaluate.add_argument("--exit-code", type=int, required=True)
    run = _add(commands, "run", cmd_run, "run and judge one executor", "build-dir", "plan",
               "probes", "executor", "out-dir")
    run.add_argument("--jobs", type=int, default=2)
    run.add_argument("--bundle-sha256")
    bundle = _add(commands, "bundle", cmd_bundle, "package the regression bundle", "workspace",
                  "build-dir", "plan", "out")
    bundle.add_argument("--github-output")
    _add(commands, "restore", cmd_restore, "check and extract the bundle", "tar", "sha256",
         "workspace")
    summary = _add(commands, "summary", cmd_summary, "judge the Linux PR tests", "needs",
                   "results-dir")
    summary.add_argument("--plan-digest", default="")
    summary.add_argument("--bundle-sha256", default="")
    summary.add_argument("--summary")
    summary.add_argument("--scope", choices=(*ci_selection.SCOPE_SHARDS, "rust"), default="all")
    _add(commands, "preflight", cmd_preflight, "check a restored bundle before a shard runs",
         "build-dir", "plan", "plan-digest", "probes", "executor")
    return top


def main(argv=None):
    """Run one CI operation and report contract failures to GitHub Actions."""
    args = parser().parse_args(argv)
    try:
        return args.run(args)
    except (ci_selection.SelectionError, ci_bundle.BundleError, ci_results.RuntimeMismatch,
            native_timing_profile.ProfileError) as error:
        print(f"::error::{error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
