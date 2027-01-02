#!/usr/bin/env python3
"""Run Kani's tests/kani harnesses through the Rust frontend.

One copy per #[kani::proof] fn: that fn is renamed `main` and the other
harness fns of the file are removed; #[cfg(kani)], #[kani::proof] and
#[kani::unwind(..)] are stripped and doc comments become plain comments;
kani::any::<T>(), `let x: T = kani::any()` on a scalar T and kani::assume are
rewritten to the esbmc runtime. A harness whose own text (attributes
included) still names `kani::`, or whose file defines a `main` that is not a
harness, is dropped. The expected verdict is FAILED when the file contains
`kani-verify-fail`, otherwise SUCCESSFUL.

Prints one TSV line per harness (outcome, file, harness) and a summary.
"""

import argparse
import collections
import concurrent.futures
import re
import subprocess
import tempfile
from pathlib import Path

SCALARS = "bool|u8|u16|u32|u64|usize|i8|i16|i32|i64|isize|f32|f64"
PROOF = re.compile(r"#\[kani::proof\]")
FN = re.compile(r"\bfn\s+(\w+)")
ANY_TURBOFISH = re.compile(r"kani::any::<\s*(" + SCALARS + r")\s*>\(\)")
ANY_LET = re.compile(r"(let\s+(?:mut\s+)?\w+\s*:\s*(" + SCALARS + r")\s*=\s*)kani::any\(\)")
STRIP = re.compile(r"^\s*#\[(?:cfg\(kani\)|kani::proof|kani::unwind\([^)]*\))\]\s*$")
MAIN = re.compile(r"\bfn\s+main\s*\(")


def body_end(src, start):
    """Index after the `}` closing the first `{` at or after start."""
    depth = 0
    i = start
    in_str = False
    while i < len(src):
        c = src[i]
        if in_str:
            if c == "\\":
                i += 1
            elif c == '"':
                in_str = False
        elif src.startswith("//", i):
            i = src.find("\n", i)
            if i < 0:
                return len(src)
            continue
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(src)


def attr_start(src, proof_pos):
    """Start of the line block of attributes and doc comments above proof_pos."""
    line_start = src.rfind("\n", 0, proof_pos) + 1
    while line_start > 0:
        prev_start = src.rfind("\n", 0, line_start - 1) + 1
        prev = src[prev_start:line_start].strip()
        if prev.startswith("#[") or prev.startswith("///"):
            line_start = prev_start
        else:
            break
    return line_start


def harnesses(src):
    """(attr_start, fn_name_start, fn_name_end, end) for each harness."""
    result = []
    for m in PROOF.finditer(src):
        fn = FN.search(src, m.end())
        if not fn:
            continue
        result.append((attr_start(src, m.start()), fn.start(1), fn.end(1), body_end(src, fn.end())))
    return result


def rewrite(text):
    """Replace the Kani APIs the runtime mirrors and strip Kani attributes."""
    text = ANY_TURBOFISH.sub(lambda m: f"esbmc::any_{m.group(1)}()", text)
    text = ANY_LET.sub(lambda m: f"{m.group(1)}esbmc::any_{m.group(2)}()", text)
    text = text.replace("kani::assume(", "esbmc::assume(")
    lines = []
    for line in text.split("\n"):
        if STRIP.match(line):
            lines.append("")
            continue
        lines.append(re.sub(r"^(\s*)///", r"\1//", line))
    return "\n".join(lines)


def adapt(path):
    """Yield (harness name, adapted source) or (name, None) when dropped."""
    src = path.read_text(errors="replace")
    found = harnesses(src)
    if not found:
        return
    spans = [(s, e) for s, _, _, e in found]
    other_main = any(not any(s <= m.start() < e for s, e in spans) for m in MAIN.finditer(src))
    for index, (start, n0, n1, end) in enumerate(found):
        name = src[n0:n1]
        harness = rewrite(src[start:n0] + "main" + src[n1:end])
        if "kani::" in harness or other_main:
            yield name, None
            continue
        out = []
        pos = 0
        for j, (s, _, _, e) in enumerate(found):
            out.append(rewrite(src[pos:s]))
            out.append(harness if j == index else "")
            pos = e
        out.append(rewrite(src[pos:]))
        yield name, "".join(out)


def classify(esbmc, flags, source, expected, timeout):
    """Outcome of verifying source against the expected verdict."""
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "main.rs"
        f.write_text(source)
        try:
            proc = subprocess.run([esbmc, str(f), *flags],
                                  capture_output=True,
                                  check=False,
                                  text=True,
                                  timeout=timeout)
        except subprocess.TimeoutExpired:
            return "resource-limited"
    out = proc.stdout + proc.stderr
    for verdict in ("SUCCESSFUL", "FAILED"):
        if f"VERIFICATION {verdict}" in out:
            return "match" if verdict == expected else "differs"
    if "unsupported Rust" in out or "invalid Rust MIR" in out:
        return "frontend"
    if "Rust compilation failed" in out:
        return "rustc"
    return "resource-limited" if proc.returncode < 0 or "memory" in out else "other"


def main():
    """Adapt every harness, run ESBMC on each and print the outcomes."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--esbmc", required=True)
    ap.add_argument("--kani-tests", required=True, help="path to kani/tests/kani")
    ap.add_argument("--esbmc-flag", action="append", default=[])
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--memlimit", default="6g")
    ap.add_argument("-j", type=int, default=2)
    args = ap.parse_args()
    flags = ["--memlimit", args.memlimit, *args.esbmc_flag]
    jobs = []
    dropped = 0
    root = Path(args.kani_tests)
    for path in sorted(root.rglob("*.rs")):
        expected = "FAILED" if "kani-verify-fail" in path.read_text(
            errors="replace") else "SUCCESSFUL"
        for name, source in adapt(path):
            if source is None:
                dropped += 1
                continue
            jobs.append((path.relative_to(root), name, source, expected))
    counts = collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(args.j) as pool:
        futures = {
            pool.submit(classify, args.esbmc, flags, src, exp, args.timeout): (p, n)
            for p, n, src, exp in jobs
        }
        results = []
        for fut in concurrent.futures.as_completed(futures):
            p, n = futures[fut]
            results.append((fut.result(), str(p), n))
    for outcome, p, n in sorted(results, key=lambda r: (r[1], r[2])):
        counts[outcome] += 1
        print(f"{outcome}\t{p}\t{n}")
    total = len(results)
    print(f"# harnesses {total}, dropped {dropped}")
    for k in ("match", "differs", "resource-limited", "frontend", "rustc", "other"):
        print(f"# {k} {counts[k]} ({100 * counts[k] / max(total, 1):.1f}%)")


if __name__ == "__main__":
    main()
