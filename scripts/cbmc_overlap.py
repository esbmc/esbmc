#!/usr/bin/env python3
"""Measure how much of ESBMC's C/C++ code still matches CBMC's.

ESBMC was forked from CBMC v2.9 in 2008, but neither public history reaches
back that far, so two 2011 snapshots stand in for the fork point:
  - CBMC's first git commit, 6fd0d77ad (2011-05-08), and
  - ESBMC's first git commit, 199fd987b8, "Import ESBMC 1.15.1".
Matching CBMC 2011 gives the code the two projects still share, and
ESBMC 1.15.1 against CBMC 2011 shows how much they shared in 2011. Code that
was renamed or restructured since is not counted, so the figure is a lower
bound on CBMC-derived code. Every C/C++ file under src/ is measured,
vendored libraries included.

A token counts as shared when it lies in a run of --window consecutive tokens
that also occurs in the baseline. Comments and whitespace are ignored, so
reformatting does not hide shared code. A code line counts as shared when
more than half of its tokens are.

Usage:
  git clone --filter=blob:none --no-checkout https://github.com/diffblue/cbmc
  git -C cbmc checkout 6fd0d77ad
  python3 scripts/cbmc_overlap.py --cbmc cbmc --ref v8.7
"""

import argparse
import io
import os
import re
import subprocess
import tarfile
import tempfile

ESBMC_1_15_1 = "199fd987b8"
EXTENSIONS = {".c", ".cc", ".cpp", ".h", ".hpp", ".l", ".y"}
CBMC_2011 = "6fd0d77ad"
# Comments come first and literals second, so that neither can open inside
# the other: "http://x" is a string and /* "a */ is a comment.
TOKEN = re.compile(r'(//[^\n]*|/\*.*?\*/)|"(?:\\.|[^"\\\n])*"'
                   r"|'(?:\\.|[^'\\\n])*'|[A-Za-z_]\w*|\d[\w.]*|::|->|<<=|>>="
                   r"|[-+*/%&|^!=<>]=|&&|\|\||\+\+|--|<<|>>|\S", re.S)


def tokenize(text):
    """Return (token, line) pairs, with comments removed."""
    line, last, out = 1, 0, []
    for m in TOKEN.finditer(text):
        line += text.count("\n", last, m.start())
        last = m.start()
        if not m.group(1):
            out.append((m.group(0), line))
    return out


def sources(root):
    """Yield the text of every C/C++ source file under root."""
    for directory, _, names in os.walk(root):
        for name in names:
            if os.path.splitext(name)[1] in EXTENSIONS:
                path = os.path.join(directory, name)
                with open(path, encoding="utf-8", errors="replace") as f:
                    yield f.read()


def windows(tokens, k):
    """Yield a hash of each run of k consecutive tokens."""
    words = [t for t, _ in tokens]
    return (hash(tuple(words[i:i + k])) for i in range(len(words) - k + 1))


def count_lines(tokens, seen, k):
    """Return (shared lines, code lines) of one file."""
    covered = [False] * len(tokens)
    for i, h in enumerate(windows(tokens, k)):
        if h in seen:
            covered[i:i + k] = [True] * k
    per_line = {}
    for (_, line), hit in zip(tokens, covered):
        n, c = per_line.get(line, (0, 0))
        per_line[line] = (n + 1, c + hit)
    return sum(1 for n, c in per_line.values() if 2 * c > n), len(per_line)


def overlap(base, target, k):
    """Return (shared lines, code lines) of target with respect to base."""
    seen = set()
    for text in sources(base):
        seen.update(windows(tokenize(text), k))
    shared = total = 0
    for text in sources(target):
        s, t = count_lines(tokenize(text), seen, k)
        shared += s
        total += t
    return shared, total


def export(repo, ref, path, dest):
    """Extract path at ref into dest and return its location."""
    archive = subprocess.run(["git", "-C", repo, "archive", ref, path],
                             check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(dest, **safe)
    return os.path.join(dest, path)


def main():
    """Print the overlaps with CBMC now and in 2011."""
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--cbmc", required=True,
                        help="CBMC checkout at commit 6fd0d77ad")
    parser.add_argument("--ref", default="HEAD", help="ESBMC ref to measure")
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be at least 1")
    head = subprocess.run(["git", "-C", args.cbmc, "rev-parse", "HEAD"],
                          check=False, capture_output=True, text=True).stdout
    if not head.startswith(CBMC_2011):
        parser.error(f"--cbmc must be a CBMC checkout at {CBMC_2011}")

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cbmc = os.path.join(args.cbmc, "src")
    with tempfile.TemporaryDirectory() as tmp:
        current = export(repo, args.ref, "src", os.path.join(tmp, "now"))
        old = export(repo, ESBMC_1_15_1, ".", os.path.join(tmp, "old"))
        for label, base, target in [
            (f"ESBMC {args.ref} vs CBMC 2011", cbmc, current),
            ("ESBMC 1.15.1 vs CBMC 2011", cbmc, old),
        ]:
            shared, total = overlap(base, target, args.window)
            print(f"{label:28s} {shared:7d} / {total:7d} code lines"
                  f" ({100 * shared / max(total, 1):.1f}%)")


if __name__ == "__main__":
    main()
