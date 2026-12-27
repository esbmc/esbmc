#!/usr/bin/env python3
"""
Check --partial-order against a brute-force enumeration of thread schedules
(#13766).

partial_order_compare.py compares --partial-order with the default exploration,
so an error that both share goes unseen. This script shares no code with
either: it generates small programs whose threads read and write _Atomic
globals, enumerates every interleaving of those accesses itself, and collects
the reachable tuples of read values. For each program ESBMC must then answer

  - VERIFICATION FAILED for the claim that a given tuple never occurs, for
    every reachable tuple, and
  - VERIFICATION SUCCESSFUL for the claim that one of them always occurs.

The first four programs are the litmus tests store buffering, message passing,
coherence and lost update; the others are drawn from --seed.

Usage:
    partial_order_outcomes.py [--esbmc PATH] [--programs N] [--seed N]
                              [--timeout S] [--jobs N] [--extra-args ARGS]
                              [--corrupt drop|add]

--corrupt removes a tuple from each expected set, or adds an unreachable one.
Every program must then fail, which shows that the comparison detects an error
in either direction.
"""
import argparse
import multiprocessing as mp
import os
import random
import re
import shlex
import subprocess
import sys
import tempfile

VERDICT = re.compile(r"^VERIFICATION (\w+)$", re.MULTILINE)

# An access is ("w", variable, value), ("r", variable) or ("inc", variable).
# "inc" is `v = v + 1`: an atomic read, then an atomic write.
LITMUS = [
    ("store buffering", [[("w", "x", 1), ("r", "y")], [("w", "y", 1), ("r", "x")]]),
    ("message passing", [[("w", "x", 1), ("w", "y", 1)], [("r", "y"), ("r", "x")]]),
    ("coherence", [[("w", "x", 1), ("w", "x", 2)], [("r", "x"), ("r", "x")]]),
    ("lost update", [[("inc", "x"), ("r", "x")], [("inc", "x"), ("r", "x")]]),
]


def random_program(rng):
    """Two or three threads, at most seven steps, two to four reads, and at least
    three outcomes, so that the schedule matters."""
    while True:
        threads = []
        for _ in range(rng.choice((2, 2, 3))):
            ops = []
            for _ in range(rng.randint(1, 3)):
                kind = rng.choice(("w", "r", "r", "inc"))
                access = (kind, rng.choice("xy"))
                ops.append(access + (rng.randint(1, 2), ) if kind == "w" else access)
            threads.append(ops)
        reads = sum(op[0] == "r" for ops in threads for op in ops)
        steps = sum(len(steps_of(ops)) for ops in threads)
        if 2 <= reads <= 4 and steps <= 7 and len(outcomes(threads)) >= 3:
            return threads


def steps_of(ops):
    """The atomic steps of a thread: an increment is a load and a store."""
    steps = []
    for op in ops:
        steps += [("load", op[1]), ("store", op[1])] if op[0] == "inc" else [op]
    return steps


def outcomes(threads):
    """The tuples of read values, in program order, over all interleavings."""
    steps = [steps_of(ops) for ops in threads]
    reached = set()

    def run(position, memory, loaded, reads):
        done = True
        for t, thread in enumerate(steps):
            if position[t] == len(thread):
                continue
            done = False
            step = thread[position[t]]
            after = position[:t] + (position[t] + 1, ) + position[t + 1:]
            new_memory, new_loaded, new_reads = dict(memory), dict(loaded), dict(reads)
            if step[0] == "w":
                new_memory[step[1]] = step[2]
            elif step[0] == "r":
                new_reads[(t, position[t])] = memory[step[1]]
            elif step[0] == "load":
                new_loaded[t] = memory[step[1]]
            else:
                new_memory[step[1]] = loaded[t] + 1
            run(after, new_memory, new_loaded, new_reads)
        if done:
            reached.add(tuple(reads[key] for key in sorted(reads)))

    run((0, ) * len(steps), {"x": 0, "y": 0}, {}, {})
    return reached


def c_program(threads, claim):
    """C source for the threads; claim is over the reads r0, r1, ..."""
    bodies = []
    count = 0
    for t, ops in enumerate(threads):
        lines = []
        for op in ops:
            if op[0] == "w":
                lines.append(f"  {op[1]} = {op[2]};")
            elif op[0] == "inc":
                lines.append(f"  {op[1]} = {op[1]} + 1;")
            else:
                lines.append(f"  r{count} = {op[1]};")
                count += 1
        body = "\n".join(lines)
        bodies.append(f"void *thread{t}(void *arg)\n{{\n{body}\n  return 0;\n}}\n")
    ids = ", ".join(f"t{t}" for t in range(len(threads)))
    creates = "".join(f"  pthread_create(&t{t}, 0, thread{t}, 0);\n" for t in range(len(threads)))
    joins = "".join(f"  pthread_join(t{t}, 0);\n" for t in range(len(threads)))
    reads = ", ".join(f"r{i}" for i in range(count))
    return ("#include <pthread.h>\n#include <assert.h>\n"
            f"_Atomic int x, y;\nint {reads};\n" + "".join(bodies) + "int main(void)\n{\n"
            f"  pthread_t {ids};\n{creates}{joins}  assert({claim});\n  return 0;\n}}\n")


def equals(outcome):
    return "(" + " && ".join(f"r{i} == {v}" for i, v in enumerate(outcome)) + ")"


def queries(expected):
    """The (claim, verdict) pairs that pin the reachable tuples to expected."""
    pairs = [(f"!{equals(outcome)}", "FAILED") for outcome in sorted(expected)]
    return pairs + [(" || ".join(map(equals, sorted(expected))), "SUCCESSFUL")]


def corrupt(expected, how):
    if how == "add":
        width = len(next(iter(expected)))
        return expected | {(9, ) * width}
    return set(sorted(expected)[1:]) if how == "drop" else expected


def check(job):
    esbmc, extra, timeout, name, threads, claim, wanted = job
    source = c_program(threads, claim)
    with tempfile.TemporaryDirectory(prefix="po-outcomes-") as work:
        with open(os.path.join(work, "main.c"), "w", encoding="utf-8") as f:
            f.write(source)
        try:
            proc = subprocess.run([esbmc, "main.c", "--partial-order"] + extra,
                                  cwd=work,
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,
                                  timeout=timeout,
                                  check=False)
        except subprocess.TimeoutExpired:
            return name, source, wanted, "TIMEOUT"
    found = VERDICT.findall(proc.stdout.decode("utf-8", errors="replace"))
    return name, source, wanted, found[-1] if found else f"exit {proc.returncode}"


def parse_options():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--esbmc", default="esbmc")
    parser.add_argument("--programs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=13766)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--corrupt", choices=("drop", "add"))
    opts = parser.parse_args()
    if os.sep in opts.esbmc:
        opts.esbmc = os.path.abspath(opts.esbmc)
    return opts


def program_jobs(name, threads, opts):
    """The runs that pin one program, and how many tuples it reaches."""
    reachable = outcomes(threads)
    # Without its only tuple a program would have nothing left to claim.
    if opts.corrupt == "drop" and len(reachable) == 1:
        return [], 1
    extra = shlex.split(opts.extra_args)
    return [(opts.esbmc, extra, opts.timeout, name, threads, claim, wanted)
            for claim, wanted in queries(corrupt(reachable, opts.corrupt))], len(reachable)


def main():
    opts = parse_options()
    rng = random.Random(opts.seed)
    programs = LITMUS[:opts.programs]
    while len(programs) < opts.programs:
        programs.append((f"random {len(programs)}", random_program(rng)))

    jobs = []
    tuples = 0
    for name, threads in programs:
        runs, reachable = program_jobs(name, threads, opts)
        jobs += runs
        tuples += reachable

    with mp.Pool(opts.jobs) as pool:
        results = pool.map(check, jobs, chunksize=1)

    wrong = [r for r in results if r[2] != r[3]]
    for name, source, wanted, got in wrong:
        print(f"MISMATCH {name}: expected {wanted}, got {got}\n{source}")
    failing = len({r[0] for r in wrong})
    print(f"programs: {len(programs)}, reachable tuples: {tuples}, runs: {len(results)}")
    print(f"mismatches: {len(wrong)} in {failing} programs")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
