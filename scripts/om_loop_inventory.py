#!/usr/bin/env python3
"""Inventory of the loops in ESBMC's operational models.

  scripts/om_loop_inventory.py                       count and classify
  scripts/om_loop_inventory.py --list                one line per loop
  scripts/om_loop_inventory.py --reach SUITE ...     loops tests really reach

The classes are read off the source text (off the AST for Python models), so
they are a triage aid, not an analysis. Each loop gets the first class that
matches, in the order of CLASSES; nesting and extra exits are counted
separately because they cut across the classes. Macros are not expanded.

--reach runs `esbmc --show-loops` on every test of a suite with the test's own
flags and counts the tests in which each loop is linked and reachable from the
entry point after the GOTO passes. It does not say that symbolic execution
enters the loop.
"""
import argparse
import ast
import collections
import concurrent.futures as cf
import os
import re
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TREES = {
    "C": "src/c2goto/library",
    "C++": "src/cpp/library",
    "Python": "src/python-frontend/models",
}
CLASSES = [
    "constant bound", "container traversal", "floating-point", "terminator search",
    "two-pointer walk", "copy or fill", "accumulator", "bounded counter", "other"
]
Loop = collections.namedtuple("Loop", "lang file line cls nested exits head")


def blank(match):
    """The matched text with everything but its newlines blanked out."""
    return re.sub(r"[^\n]", " ", match.group(0))


def strip_text(text):
    """C source without comments, literals and directives, same line numbers."""
    text = re.sub(r"/\*.*?\*/|//[^\n]*", blank, text, flags=re.S)
    text = re.sub(r"'(?:\\.|[^'\\\n])+'", lambda m: "0" * len(m.group(0)), text)
    text = re.sub(r'"(?:\\.|[^"\\\n])*"', blank, text)
    return re.sub(r"^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", blank, text, flags=re.M)


def closing(text, start):
    """Index of the bracket that closes the one at start."""
    pair = {"(": ")", "{": "}"}
    depth = 0
    for i in range(start, len(text)):
        if text[i] == text[start]:
            depth += 1
        elif text[i] == pair[text[start]]:
            depth -= 1
            if depth == 0:
                return i
    return len(text) - 1


def statement_end(text, i):
    """Index just past the statement that starts at or after i."""
    while i < len(text) and text[i].isspace():
        i += 1
    if text.startswith("{", i):
        return closing(text, i) + 1
    m = re.compile(r"(for|while|if|switch)\b\s*(?=\()").match(text, i)
    if m:
        end = statement_end(text, closing(text, m.end()) + 1)
        other = re.compile(r"\s*else\b").match(text, end)
        return statement_end(text, other.end()) if m[1] == "if" and other else end
    m = re.compile(r"do\b").match(text, i)
    if m:
        i = statement_end(text, m.end())
    end = text.find(";", i)
    return len(text) if end < 0 else end + 1


def classify(head, body):
    """The class of a C or C++ loop with the given head and body text."""
    cond = head.split(";")[1] if head.count(";") >= 2 else head
    writes = re.search(r"(\w\s*\]|\*\s*\w+(\+\+)?|\*\s*\(.*?\))\s*=(?!=)", body)
    steps = set(re.findall(r"(\w+)\s*(?:\+\+|--)|(?:\+\+|--)\s*(\w+)", head + body))
    rules = [
        (r"[<>]=?\s*\(?(\d+[uUlL]*|[A-Z_]{3,}[A-Z_0-9]*)\)?\s*$", cond),
        (r"\bbegin\s*\(|\bend\s*\(|->\s*next|\w+\s*!=\s*(last|end|l)\b|[^:]:[^:]", head),
        (r"\b(double|float|fabs|isnan)\b", head + body),
    ]
    for cls, (pattern, text) in zip(CLASSES, rules):
        if re.search(pattern, text):
            return cls
    if not re.search(r"[<>]", cond) and re.search(r"\*|\[|^\s*(1|true)?\s*$", cond):
        return "terminator search"
    if len(steps) > 1 and not writes:
        return "two-pointer walk"
    if writes:
        return "copy or fill"
    if re.search(r"[+\-*|^]=", body):
        return "accumulator"
    return "bounded counter" if re.search(r"[<>]|--|!=", cond) else "other"


def c_loops(lang, path, text):
    """Every for, while and do loop of a C or C++ source."""
    text = strip_text(text)
    spans = []
    tails = set()
    for m in re.finditer(r"\b(for|while|do)\b", text):
        if m.start() in tails:
            continue
        if m[1] == "do":
            end = statement_end(text, m.end())
            tail = re.compile(r"\s*(while)\s*(?=\()").match(text, end)
            if not tail:
                continue
            tails.add(tail.start(1))
            close = closing(text, tail.end())
            spans.append((m.start(), close, text[tail.end() + 1:close], text[m.end():end]))
            continue
        paren = re.compile(r"\s*(?=\()").match(text, m.end())
        if not paren:
            continue
        close = closing(text, paren.end())
        end = statement_end(text, close + 1)
        spans.append((m.start(), end, text[paren.end() + 1:close], text[close + 1:end]))
    for start, end, head, body in spans:
        if re.fullmatch(r"\s*(0|false)\s*", head):
            continue
        nested = any(s < start and end <= e for s, e, _, _ in spans)
        exits = len(re.findall(r"\b(?:break|return|goto|throw)\b", body))
        yield Loop(lang, path,
                   text.count("\n", 0, start) + 1, classify(head, body), nested, exits,
                   " ".join(head.split()))


def classify_py(node):
    """The class of a Python loop."""
    body = ast.unparse(node)
    if isinstance(node, ast.For):
        if not ast.unparse(node.iter).startswith("range("):
            return "container traversal"
        if all(isinstance(a, ast.Constant) for a in node.iter.args):
            return "constant bound"
    if re.search(r"\bfloat\b|\d\.\d", body):
        return "floating-point"
    if any(
            isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript)
            for n in ast.walk(node)) or ".append(" in body:
        return "copy or fill"
    if any(
            isinstance(n, ast.AugAssign) and not isinstance(n.value, ast.Constant)
            for n in ast.walk(node)):
        return "accumulator"
    return "bounded counter" if re.search(r"[<>]|range\(",
                                          body.split("\n", maxsplit=1)[0]) else "other"


def py_loops(path, text):
    """Every for and while loop of a Python model."""
    tree = ast.parse(text)
    kinds = (ast.For, ast.While)
    inner = {
        id(n)
        for o in ast.walk(tree) if isinstance(o, kinds) for n in ast.walk(o) if n is not o
    }
    for node in ast.walk(tree):
        if isinstance(node, kinds):
            exits = sum(isinstance(n, (ast.Break, ast.Return, ast.Raise)) for n in ast.walk(node))
            yield Loop("Python", path, node.lineno, classify_py(node),
                       id(node) in inner, exits,
                       ast.unparse(node).split("\n", maxsplit=1)[0])


def inventory():
    """Every loop of the operational models."""
    loops = []
    for lang, tree in TREES.items():
        for base, _, names in sorted(os.walk(os.path.join(ROOT, tree))):
            for name in sorted(names):
                path = os.path.join(base, name)
                if lang != "Python" and name.endswith((".md", ".txt", ".py", ".cmake")):
                    continue
                if lang == "Python" and not name.endswith(".py"):
                    continue
                with open(path, encoding="utf-8", errors="replace") as f:
                    text = f.read()
                rel = os.path.relpath(path, ROOT)
                loops += py_loops(rel, text) if lang == "Python" else c_loops(lang, rel, text)
    return loops


def report(loops):
    """Print the classes by language as a Markdown table."""
    print("| class | " + " | ".join(TREES) + " | total |")
    print("|---" * (len(TREES) + 2) + "|")
    rows = [(c, lambda x, c=c: x.cls == c) for c in CLASSES]
    rows += [("**all**", lambda x: True), ("inside another loop", lambda x: x.nested),
             ("break, return, goto or throw inside", lambda x: x.exits > 0)]
    for name, test in rows:
        n = [sum(test(x) for x in loops if x.lang == lang) for lang in TREES]
        print(f"| {name} | " + " | ".join(map(str, n)) + f" | {sum(n)} |")


def reached(esbmc, desc, timeout):
    """(file, line, function) of each loop --show-loops prints, None if it fails."""
    with open(desc, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    if len(lines) < 3:
        return None
    try:
        out = subprocess.run([esbmc, lines[1].strip()] + shlex.split(lines[2]) + ["--show-loops"],
                             cwd=os.path.dirname(desc),
                             text=True,
                             stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,
                             errors="replace",
                             timeout=timeout,
                             check=False).stdout
    except (subprocess.TimeoutExpired, ValueError):
        return None
    if "GOTO program processing time" not in out:
        return None
    return set(re.findall(r"^ file (\S+) line (\d+)(?: column \d+)? function (\S+)", out, re.M))


def reach(args):
    """Print how many tests reach each operational-model loop."""
    descs = [
        os.path.join(b, "test.desc") for s in args.reach for b, _, n in os.walk(s)
        if "test.desc" in n
    ]
    descs = sorted(map(os.path.abspath, descs))[::args.every]
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        found = list(pool.map(lambda d: reached(args.esbmc, d, args.timeout), descs))
    ran = [f for f in found if f is not None]
    models = [{x for x in f if "esbmc-vfs" in x[0] or "/models/" in x[0]} for f in ran]
    print(f"{len(descs)} tests, {len(ran)} listed their loops, "
          f"{sum(bool(m) for m in models)} reach a model loop, "
          f"{sum(any(x[2] != '__ESBMC_atexit_handler' for x in m) for m in models)} "
          "one other than exit()'s")
    count = collections.Counter(x for m in models for x in m)
    for (file, line, function), n in count.most_common(args.top):
        print(f"{n:6} {function} {file.split('esbmc-vfs/')[-1]}:{line}")


def main():
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--reach", nargs="+", metavar="SUITE")
    ap.add_argument("--esbmc", default=os.path.join(ROOT, "build/src/esbmc/esbmc"))
    ap.add_argument("--every", type=int, default=1, help="use every N-th test only")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--top", type=int, default=40)
    args = ap.parse_args()
    args.esbmc = os.path.abspath(args.esbmc)
    if args.reach:
        return reach(args)
    loops = inventory()
    if args.list:
        for x in loops:
            print(f"{x.file}:{x.line}\t{x.cls}\tnested={x.nested}\texits={x.exits}\t{x.head}")
        return None
    return report(loops)


if __name__ == "__main__":
    sys.exit(main())
