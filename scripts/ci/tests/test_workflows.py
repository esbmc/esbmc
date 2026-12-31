"""Contracts between the checked-in workflows and the summary gate."""

import ci_fixture  # pylint: disable=unused-import
from pathlib import Path
import unittest

import yaml

import ci_changes
import ci_gate

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"


def workflow(name):
    with (WORKFLOWS / name).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


class WorkflowTest(unittest.TestCase):

    def test_linux_check_names_are_stable(self):
        jobs = workflow("ci-pull-request.yml")["jobs"]
        expected = {
            "checks": "Style and CI helper checks",
            "linux-build": "Linux / Build ESBMC (llvm-22 DebugOpt)",
            "linux-regression": "Linux / Regression shards",
            "cpython-check": "Linux / CPython regression check",
            "linux-test-summary": "Linux / Regression summary",
        }
        self.assertEqual({job: jobs[job]["name"] for job in expected}, expected)

    def test_closing_a_pr_cancels_its_run_without_a_runner(self):
        closed = workflow("ci-cancel-merged-pr.yml")
        # YAML 1.1 reads the `on` key as true.
        self.assertEqual(closed[True], {"pull_request": {"types": ["closed"]}})
        self.assertEqual(closed["concurrency"], workflow("ci-pull-request.yml")["concurrency"])
        self.assertIn("github.event.pull_request.number", closed["concurrency"]["group"])
        self.assertIs(closed["concurrency"]["cancel-in-progress"], True)
        for job in closed["jobs"].values():
            self.assertEqual(job["if"], "${{ github.event.action != 'closed' }}")

    def test_shards_do_not_depend_on_cpython(self):
        jobs = workflow("ci-pull-request.yml")["jobs"]
        self.assertEqual(jobs["linux-regression"]["needs"], ["linux-build"])
        self.assertEqual(set(jobs["linux-test-summary"]["needs"]),
                         {*ci_gate.REQUIRED_JOBS, *ci_gate.RUST_SCOPE_JOBS})
        self.assertIn("cpython-check", ci_gate.REQUIRED_JOBS)
        self.assertEqual(jobs["linux-test-summary"]["if"],
                         "${{ always() && needs.changes.outputs.code != 'false' }}")

    def test_path_filtered_jobs_run_unless_told_not_to(self):
        jobs = workflow("ci-pull-request.yml")["jobs"]
        self.assertEqual(
            jobs["changes"]["outputs"],
            {name: f"${{{{ steps.paths.outputs.{name} }}}}"
             for name in ci_changes.affected([])})
        for job, output in (("linux-build", "build"), ("cpython-check", "build"),
                            ("rust-frontend", "rust")):
            self.assertEqual(jobs[job]["needs"], ["changes"], job)
            self.assertEqual(
                jobs[job]["if"],
                f"${{{{ !cancelled() && needs.changes.outputs.{output} != 'false' }}}}")
        self.assertEqual(jobs["linux-regression"]["if"],
                         "${{ !cancelled() && needs.linux-build.result == 'success' }}")

    def test_coverage_never_runs_fork_code_or_holds_the_pr_run(self):
        self.assertNotIn("coverage", workflow("ci-pull-request.yml")["jobs"])
        coverage = workflow("ci-coverage.yml")
        self.assertNotEqual(coverage["concurrency"]["group"],
                            workflow("ci-pull-request.yml")["concurrency"]["group"])
        condition = coverage["jobs"]["coverage"]["if"]
        self.assertIn("head.repo.full_name == github.repository", condition)
        self.assertIn("github.event.action != 'closed'", condition)

    def test_plan_and_gate_get_the_same_scope(self):
        jobs = workflow("ci-pull-request.yml")["jobs"]
        scope = "${{ needs.changes.outputs.scope || 'all' }}"
        self.assertEqual(jobs["linux-build"]["with"]["test-scope"], scope)
        judge = jobs["linux-test-summary"]["steps"][-1]
        self.assertEqual(judge["env"]["SCOPE"], scope)
        self.assertIn('--scope "$SCOPE"', judge["run"])
        steps = workflow("aux-build-unix.yml")["jobs"]["build"]["steps"]
        plan = next(step for step in steps if step.get("name") == "Plan the Linux tests")
        self.assertEqual(plan["env"]["SCOPE"], "${{ inputs.test-scope }}")
        self.assertIn('--scope "$SCOPE"', plan["run"])

    def test_bundle_is_uploaded_before_producer_tests(self):
        build = workflow("aux-build-unix.yml")["jobs"]["build"]
        steps = build["steps"]
        names = [step.get("name") for step in steps]
        plan = names.index("Plan the Linux tests")
        bundle = names.index("Package the regression bundle")
        upload = names.index("Upload the regression bundle")
        run = names.index("Run the producer's tests")
        self.assertLess(plan, bundle)
        self.assertLess(bundle, upload)
        self.assertLess(upload, run)
        self.assertNotIn("linux_tests.py run", steps[plan]["run"])
        self.assertTrue(steps[run]["continue-on-error"])
        self.assertLess(
            steps[run]["timeout-minutes"],
            build["timeout-minutes"] if isinstance(build["timeout-minutes"], int) else 180)
        self.assertIn("--executor producer", steps[run]["run"])
        self.assertIn('--bundle-sha256 "$SHA256"', steps[run]["run"])
        self.assertEqual(steps[run]["env"]["SHA256"], "${{ steps.bundle.outputs.bundle-sha256 }}")
        self.assertNotIn("continue-on-error", build)
        for index in (plan, bundle, upload):
            self.assertNotIn("continue-on-error", steps[index])
        reports = steps[names.index("Upload the producer's results")]
        self.assertIn("always()", reports["if"])

    def test_producer_loads_the_checked_in_native_profile(self):
        steps = workflow("aux-build-unix.yml")["jobs"]["build"]["steps"]
        plan = next(step for step in steps if step.get("name") == "Plan the Linux tests")
        self.assertEqual(plan["env"]["NATIVE_TIMING_PROFILE"],
                         "scripts/ci/native-timing-profile.json")

    def test_cpython_check_requires_packages_and_a_nonempty_run(self):
        steps = workflow("aux-cpython-check.yml")["jobs"]["check"]["steps"]
        install = next(step["run"] for step in steps
                       if step.get("name") == "Install the Python runtime")
        self.assertIn('PATH="/bin:$PATH"', install)
        run = next(step["run"] for step in steps
                   if step.get("name") == "Check Python regression tests")
        self.assertIn('export PATH="/bin:$PATH"', run)
        self.assertIn("scripts/python-requirements.txt", run)
        self.assertIn("importlib.metadata", run)
        self.assertIn("set -o pipefail", run)
        self.assertIn("| tee cpython-check.log", run)
        self.assertIn("grep -q '^>>> Testing' cpython-check.log", run)


if __name__ == "__main__":
    unittest.main()
