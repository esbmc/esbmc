"""Timing evidence is data, and must match the producer's inventory."""

import ci_fixture  # pylint: disable=unused-import
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

import native_timing_profile as profile
import ci_selection


class EvidenceTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.prepare({
            "cpp": ["regression/cpp/a"],
            "c-and-tools": ["regression/c/b", "regression/c/skip"]
        })

    def prepare(self, executors):
        self.plan = {"executors": executors}
        self.plan["digest"] = ci_selection.plan_digest(self.plan)
        self.metadata = {
            "run_id": "123",
            "run_attempt": "1",
            "checkout_sha": "a" * 40,
            "head_sha": "a" * 40,
            "ctest": "3.31.6",
            "configuration": "llvm-22 DebugOpt -j2",
            "created_at": "2026-12-02T00:00:00Z",
            "artifacts": []
        }
        bundle_metadata = self.root / "ci-bundle" / "metadata.json"
        bundle_metadata.parent.mkdir(exist_ok=True)
        self.write(
            bundle_metadata,
            dict(self.metadata, ctest="ctest version 3.31.6", plan_digest=self.plan["digest"]))
        self.bundle = self.root / "bundle.tar.zst"
        subprocess.run([
            "tar", "-I", "zstd", "-cf",
            str(self.bundle), "-C",
            str(self.root), "ci-bundle/metadata.json"
        ],
                       check=True)
        self.directories = []
        for index, (executor, names) in enumerate(self.plan["executors"].items()):
            directory = self.root / executor
            directory.mkdir()
            self.directories.append(str(directory))
            tests = [{"name": name, "time": 0.25, "result": "passed"} for name in names]
            if executor == "c-and-tools":
                tests[-1]["result"] = "skipped"
            self.write(directory / "timing.json", {"errors": [], "tests": tests})
            self.write(
                directory / "report.json", {
                    "executor": executor,
                    "plan_digest": self.plan["digest"],
                    "bundle_sha256": profile.file_digest(self.bundle),
                    "run_id": "123",
                    "run_attempt": "1",
                    "exit_code": 0,
                    "problems": [],
                    "expected": len(names),
                    "outcomes": {
                        t["name"]: t["result"]
                        for t in tests
                    }
                })
            self.metadata["artifacts"].append({
                "id": index + 1,
                "name": f"linux-result-{executor}-1",
                "digest": "d" * 64,
                "workflow_run": {
                    "id": 123,
                    "head_sha": "a" * 40
                }
            })
            archive_path = self.root / f"{index + 1}.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                for filename in ("report.json", "timing.json"):
                    archive.write(directory / filename, filename)
            self.metadata["artifacts"][-1]["digest"] = profile.file_digest(archive_path)

    @staticmethod
    def write(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    def generate(self):
        return profile.build_profile(self.plan, self.directories, self.metadata, self.root,
                                     self.bundle)

    def test_complete_evidence_is_reproducible_and_skips_have_no_weight(self):
        result = self.generate()
        self.assertEqual(result, self.generate())
        self.assertEqual(result["times"], {"regression/cpp/a": 0.25, "regression/c/b": 0.25})
        self.assertEqual(result["skipped"], ["regression/c/skip"])
        path = self.root / "profile.json"
        self.write(path, result)
        self.assertEqual(profile.load(path), result["times"])

    def test_complete_four_native_layout_can_refresh_the_profile(self):
        self.prepare({f"native-{i}": [f"regression/c/test-{i}"] for i in range(1, 5)})
        result = self.generate()
        self.assertEqual(len(result["times"]), 4)
        self.assertEqual(set(result["provenance"]["executors"]), profile.LAYOUTS[1])

    def test_mixed_layout_and_truncated_profile_are_rejected(self):
        self.plan["executors"]["native-1"] = ["regression/extra/missing"]
        self.plan["digest"] = ci_selection.plan_digest(self.plan)
        for directory in self.directories:
            path = Path(directory) / "report.json"
            data = profile.read_json(path)
            data["plan_digest"] = self.plan["digest"]
            self.write(path, data)
        with self.assertRaises(profile.ProfileError):
            self.generate()
        del self.plan["executors"]["native-1"]
        self.plan["digest"] = ci_selection.plan_digest(self.plan)
        for directory in self.directories:
            path = Path(directory) / "report.json"
            data = profile.read_json(path)
            data["plan_digest"] = self.plan["digest"]
            self.write(path, data)
        result = self.generate()
        del result["times"]["regression/cpp/a"]
        path = self.root / "truncated.json"
        self.write(path, result)
        with self.assertRaises(profile.ProfileError):
            profile.load(path)

    def test_cli_reports_invalid_json_and_missing_files_without_tracebacks(self):
        metadata, plan, output = (self.root / name
                                  for name in ("metadata.json", "plan.json", "out.json"))
        self.write(metadata, self.metadata)
        self.write(plan, self.plan)
        args = [
            "--out",
            str(output), "--plan",
            str(plan), "--metadata",
            str(metadata), "--archives-dir",
            str(self.root), "--bundle",
            str(self.bundle), *self.directories
        ]
        self.assertEqual(profile.main(args), 0)
        first = output.read_bytes()
        self.assertEqual(profile.main(args), 0)
        self.assertEqual(output.read_bytes(), first)
        metadata.write_text("{invalid", encoding="utf-8")
        self.assertEqual(profile.main(args), 1)
        metadata.unlink()
        self.assertEqual(profile.main(args), 1)

    def test_invalid_reports_cannot_be_used_as_baseline(self):
        path = self.root / "cpp/report.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for field, value in (("exit_code", 8), ("problems", ["missing result"]),
                             ("plan_digest", "e" * 64), ("bundle_sha256", "e" * 64),
                             ("run_id", "456"), ("expected", 2), ("outcomes", {}), ("metrics", {
                                 "oom_kills": 1
                             })):
            with self.subTest(field=field):
                self.write(path, dict(original, **{field: value}))
                with self.assertRaises(profile.ProfileError):
                    self.generate()
        self.write(path, original)
        with self.assertRaises(profile.ProfileError):
            profile.build_profile(self.plan, self.directories[:1], self.metadata)

    def test_invalid_durations_statuses_and_provenance_are_rejected(self):
        path = self.root / "cpp/timing.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for field, value in (("time", True), ("time", float("nan")), ("time", -1),
                             ("time", float("inf")), ("result", "not-run")):
            with self.subTest(field=field, value=value):
                data = copy.deepcopy(original)
                data["tests"][0][field] = value
                self.write(path, data)
                with self.assertRaises(profile.ProfileError):
                    self.generate()
        self.write(path, original)
        self.metadata["artifacts"][0]["workflow_run"]["head_sha"] = "e" * 40
        with self.assertRaises(profile.ProfileError):
            self.generate()

    def test_checkout_and_archive_bytes_are_bound_to_producer(self):
        self.metadata["checkout_sha"] = "f" * 40
        with self.assertRaisesRegex(profile.ProfileError, "bundle metadata"):
            self.generate()
        self.metadata["checkout_sha"] = "a" * 40
        (self.root / "1.zip").write_bytes(b"corrupted")
        with self.assertRaisesRegex(profile.ProfileError, "ZIP digest"):
            self.generate()

    def test_profile_loader_rejects_unknown_schema_and_empty_evidence(self):
        path = self.root / "profile.json"
        for value in ({
                "schema_version": 999,
                "times": {
                    "a": 1
                }
        }, {
                "schema_version": 1,
                "times": {}
        }, {
                "schema_version": 1,
                "times": {
                    "a": True
                }
        }):
            self.write(path, value)
            with self.assertRaises(profile.ProfileError):
                profile.load(path)

    def test_loader_rejects_damaged_weights_coverage_and_source_metadata(self):
        original = self.generate()
        path = self.root / "damaged.json"
        variants = [(("times", ), {
            "a": True
        }), (("times", ), {
            "a": 0
        }), (("times", ), {}), (("skipped", ), None), (("coverage", ), {}),
                    (("provenance", ), None), (("provenance", "executors"), "cpp"),
                    (("provenance", "executors"), []), (("provenance", "artifacts"), {}),
                    (("provenance", "ctest"), ""), (("provenance", "checkout_sha"), "bad"),
                    (("provenance", "plan_digest"), None)]
        for keys, value in variants:
            with self.subTest(keys=keys):
                data = copy.deepcopy(original)
                target = data
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                self.write(path, data)
                with self.assertRaises(profile.ProfileError):
                    profile.load(path)

    def test_fallback_uses_suite_maximum_then_global_maximum(self):
        times = {"regression/c/a": 0.2, "regression/c/b": 0.5, "regression/cpp/a": 2}
        names = ["regression/c/a", "regression/c/new", "regression/other/new"]
        weights, missing = profile.weights_for(names, times)
        self.assertEqual(weights, dict(zip(names, [0.2, 0.5, 2])))
        self.assertEqual(missing, names[1:])


if __name__ == "__main__":
    unittest.main()
