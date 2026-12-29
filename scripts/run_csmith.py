#!/usr/bin/env python3

import os
import resource
import signal
import sys
import subprocess

from multiprocessing import Process
import time

import shutil

# Per process, as the regression suite's default (ESBMC_REGRESS_MEMORY_LIMIT).
MEMORY_LIMIT = 8 * 1024**3
# Seconds between SIGTERM, on which esbmc removes its temporaries, and SIGKILL.
TERM_GRACE = 3


def limit_memory():
    try:
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))
    except (ValueError, OSError):
        pass  # macOS does not support RLIMIT_AS


def kill_group(ps):
    """Kill the session that `ps` leads, with the processes esbmc forked"""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(ps.pid, sig)
            ps.wait(TERM_GRACE)
        except (ProcessLookupError, PermissionError):
            return  # Nothing left; macOS reports a group of zombies as EPERM
        except subprocess.TimeoutExpired:
            pass


class Csmith:
    """Wrapper for Csmith"""
    def __init__(self, csmith: str, csmith_inc: str, csmith_args=""):
        if not os.path.exists(csmith):
            raise ValueError(f'{csmith} does not exist!')
        if not os.path.exists(os.path.join(csmith_inc, "csmith.h")):
            raise ValueError(f'{csmith_inc} does not contain csmith.h!')
        self.csmith = csmith
        self.csmith_inc = csmith_inc
        self.csmith_args = csmith_args

    def generate_c_file(self, output, timeout):
        """Run csmith using `args` and saving in `output`"""
        cmd = f'{self.csmith} {self.csmith_args}'
        cmd_out = subprocess.check_output(cmd.split(), timeout=timeout).decode()

        with open(output, 'w') as f:
            f.write(cmd_out)

class ESBMC:
    """Wrapper for ESBMC"""

    def __init__(self, esbmc: str, esbmc_args=""):
        if not os.path.exists(esbmc):
            raise ValueError(f'{esbmc} does not exist!')
        self.esbmc = esbmc
        self.esbmc_args = esbmc_args

    def run(self, csmith_inc, csmith_file="", timeout=10) -> int:
        """Run esbmc with `args` and return exit code"""
        cmd = f'{self.esbmc} -I{csmith_inc} {csmith_file} {self.esbmc_args}'
        print("Running " + cmd)
        with subprocess.Popen(cmd.split(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              start_new_session=True) as ps:
            try:
                output = ps.communicate(timeout=timeout)
                print(ps.returncode, output)
                return ps.returncode
            except subprocess.TimeoutExpired:
                print("TimeoutExpired")
                return 0
            finally:
                kill_group(ps)

class Driver:
    """Main driver"""

    def __init__(self, csmith: Csmith, esbmc: ESBMC, esbmc_timeout=10):
        self.csmith = csmith
        self.esbmc = esbmc
        self.esbmc_timeout = int(esbmc_timeout)

    def _main(self, timeout):
        limit_memory()
        deadline = time.monotonic() + timeout
        if not os.path.exists('csmith-tests/'):
            os.makedirs('csmith-tests')
        counter = 0
        while (remaining := deadline - time.monotonic()) > 0:
            counter = counter + 1
            c_file = "csmith-tests/" + str(counter) + ".c"
            # 1. Generate C file
            try:
                self.csmith.generate_c_file(c_file, remaining)
            except subprocess.TimeoutExpired:
                return

            # 2. Run ESBMC
            res = self.esbmc.run(self.csmith.csmith_inc, c_file,
                                 min(self.esbmc_timeout, deadline - time.monotonic()))

            # Check if an error was found
            # FUTURE: For max-coverage we probably just have to remove this 'if'
            if res != 0:                
                print("Found Error!")
                if not os.path.exists('csmith-error/'):
                    os.makedirs('csmith-error')
                shutil.copyfile(c_file, "csmith-error/error.c")
                shutil.copyfile(os.path.join(self.csmith.csmith_inc, "csmith.h"), "csmith-error/csmith.h")
                with open("csmith-error/desc") as f:
                    f.write(self.esbmc.esbmc_args)
                    f.write(res)
                return


    def run(self, timeout=100):
        """Start driver with defined timeout"""
        # A process, so that an exception in it does not fail the test
        ps = Process(target=self._main, args=(int(timeout),))
        ps.start()
        ps.join()

def main():
    print("Running csmith over esbmc...")
    csmith = sys.argv[1]
    csmith_inc = sys.argv[2]
    csmith_args = sys.argv[3]

    esbmc = sys.argv[4]
    esbmc_args = sys.argv[5]
    esbmc_timeout = sys.argv[6]

    driver_timeout = sys.argv[7]

    csmith_obj = Csmith(csmith, csmith_inc, csmith_args)
    esbmc_obj = ESBMC(esbmc, esbmc_args)

    driver = Driver(csmith_obj, esbmc_obj, esbmc_timeout)
    driver.run(driver_timeout)

    print("Done")

if __name__ == "__main__":
    main()
