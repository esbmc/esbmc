"""Contracts between the checked-in workflows and the summary gate."""

import ci_fixture  # pylint: disable=unused-import
from pathlib import Path
import unittest

import yaml

import ci_gate

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"


def workflow(name):
    with (WORKFLOWS / name).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


class WorkflowTest(unittest.TestCase):

    def test_linux_check_names_are_stable(self):
        jobs = workflow("ci-pull-request.yml")["jobs"]
        expected = {
            "ci-helpers": "Linux / CI helper tests",
            "linux-build": "Linux / Build ESBMC (llvm-22 DebugOpt)",
            "linux-regression": "Linux / Regression shards",
            "cpython-check": "Linux / CPython regression check",
            "linux-test-summary": "Linux / Regression summary",
        }
        self.assertEqual({job: jobs[job]["name"] for job in expected}, expected)

    def test_shards_do_not_depend_on_cpython(self):
        jobs = workflow("ci-pull-request.yml")["jobs"]
        self.assertEqual(jobs["linux-regression"]["needs"], ["linux-build"])
        self.assertEqual(set(jobs["linux-test-summary"]["needs"]), set(ci_gate.REQUIRED_JOBS))
        self.assertIn("cpython-check", ci_gate.REQUIRED_JOBS)
        self.assertEqual(jobs["linux-test-summary"]["if"], "${{ always() }}")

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


if __name__ == "__main__":
    unittest.main()
