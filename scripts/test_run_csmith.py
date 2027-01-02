#!/usr/bin/env python3
"""Self-test for run_csmith.py: no esbmc process outlives the driver.

Run: python3 scripts/test_run_csmith.py
"""

import os
import subprocess
import sys
import tempfile
import time
import unittest

DRIVER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "run_csmith.py")


def alive(pid):
    stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                          check=False,
                          stdout=subprocess.PIPE,
                          text=True).stdout.strip()
    return bool(stat) and not stat.startswith("Z")


class RunCsmith(unittest.TestCase):

    def drive(self, esbmc_timeout, driver_timeout):
        """Run the driver on an esbmc that forks a child, ignores SIGTERM
        and never ends, and return the pids of both from every run."""
        with tempfile.TemporaryDirectory() as tmp:

            def script(name, body):
                path = os.path.join(tmp, name)
                with open(path, "w", encoding="utf-8") as f:
                    f.write("#!/bin/sh\n" + body)
                os.chmod(path, 0o755)
                return path

            csmith = script("csmith", "echo 'int main(void){return 0;}'\n")
            esbmc = script(
                "esbmc",
                "trap '' TERM\nsleep 60 &\necho $$ $! >> pids\nexec sleep 60\n")
            with open(os.path.join(tmp, "csmith.h"), "w", encoding="utf-8"):
                pass
            subprocess.run([
                sys.executable, DRIVER, csmith, tmp, "", esbmc, "",
                str(esbmc_timeout),
                str(driver_timeout)
            ],
                           cwd=tmp,
                           check=True,
                           timeout=30,
                           stdout=subprocess.DEVNULL)
            with open(os.path.join(tmp, "pids"), encoding="utf-8") as f:
                return [int(pid) for pid in f.read().split()]

    def check_all_dead(self, pids):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and any(map(alive, pids)):
            time.sleep(0.1)
        self.assertEqual([pid for pid in pids if alive(pid)], [])

    def test_run_timeout_kills_the_forked_children(self):
        pids = self.drive(3, 10)
        self.assertGreater(len(pids), 2)
        self.check_all_dead(pids)

    def test_driver_timeout_kills_the_current_run(self):
        pids = self.drive(60, 5)
        self.assertEqual(len(pids), 2)
        self.check_all_dead(pids)


if __name__ == "__main__":
    unittest.main()
