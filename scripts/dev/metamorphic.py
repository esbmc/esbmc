#!/usr/bin/env python3
"""
Run C regression tests on rewritten variants that mean the same (#13767).

scripts/verification/symex/oracle_flag_parity.py runs one program under two
option sets. This script runs two programs under one option set, which reaches
the frontend, linking, object numbering and models that match on names. Each
test is parsed by clang and rewritten in up to four ways:

  unused   add a function nothing calls
  reverse  define the functions and globals in reverse order
  split    move every function but main to a second file
  rename   rename every function but main, and every global

A variant whose verdict differs from the original's is a divergence: one of the
two verdicts is wrong. A rewrite is skipped where it cannot keep the
meaning (a static name cannot move to another file, --unwindset numbers loops
in program order, a witness names lines) and where clang rejects its result. Skipped variants, and
runs without a verdict, are counted and never pass as agreement.

Usage:
    metamorphic.py [--esbmc PATH] [--clang PATH] [--suite DIR]
                   [--variants LIST] [--timeout S] [--jobs N] [--limit N]
                   [--offset N] [--shard I/N] [--baseline FILE]

A baseline file lists triaged divergences, one "test:variant" per line; any
other divergence fails the script.
"""
import argparse
import collections
import functools
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verification", "symex"))
# pylint: disable=import-error,wrong-import-position
from oracle_common import (  # noqa: E402
    NO_VERDICT, TIMEOUT, capture, collect_tests, drop_scratch, esbmc_path, load_baseline,
    report_baseline, scratch_dir, verdict_of)

# Options that number loops or claims in program order, or read a witness, which
# names lines.
ORDER_OPTIONS = ("--unwindset", "--claim", "--witness", "--validate-")
C2GOTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "c2goto")
HEADERS = os.path.join(C2GOTO, "headers")
# Names ESBMC or C gives a meaning, which a rename would remove.
SPECIAL_NAME = re.compile(r"main$|assert$|reach_error$|assume_abort_if_not$|_|nondet")
CLANG_FLAGS = ["-fsyntax-only", "-w", "-Wno-implicit-function-declaration", "-isystem", HEADERS]


@functools.lru_cache(maxsize=None)
def library_names():
    """The functions ESBMC's C library models: ESBMC may match one by name even
    where the program defines it."""
    names = set()
    for folder, _, files in os.walk(C2GOTO):
        for name in files:
            if name.endswith((".c", ".h")):
                with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as f:
                    names.update(re.findall(r"\b([a-z]\w*)\s*\(", f.read()))
    return names


class Skip(Exception):
    """This rewrite does not apply to this program."""


def expansion(place):
    """Where a location is in the file, outside any macro."""
    return place.get("expansionLoc", place)


def spelling(place):
    """Where the text of a location is written, possibly in a macro."""
    return place.get("spellingLoc", place)


class Decl:
    """A function or variable the test's file declares at file scope."""

    def __init__(self, node, text):
        self.name = node["name"]
        self.is_function = node["kind"] == "FunctionDecl"
        self.static = node.get("storageClass") == "static"
        self.inline = node.get("inline", False)
        self.begin = start_of(node)
        self.end = end_of(node)
        parts = node.get("inner", [])
        if self.is_function:
            bodies = [p for p in parts if p.get("kind") == "CompoundStmt"]
            self.defined = bool(bodies)
            head_end = start_of(bodies[0]) if bodies else self.end
        else:
            self.defined = node.get("storageClass") != "extern"
            head_end = self.end
            if "init" in node:
                head_end = text.rfind(b"=", self.begin, start_of(parts[-1]))
        if not (self.is_function and self.defined):
            self.end = text.find(b";", self.end) + 1
        if not self.begin < head_end <= self.end:
            raise Skip("a declaration spelled by a macro")
        self.definition = text[self.begin:self.end]
        head = text[self.begin:head_end].rstrip()
        extern = b"" if self.is_function or self.static else b"extern "
        self.declaration = extern + head + b";"


def start_of(node):
    return expansion(node["range"]["begin"])["offset"]


def end_of(node):
    end = expansion(node["range"]["end"])
    return end["offset"] + end["tokLen"]


def walk(node):
    """Every AST node below node, in the order clang printed them."""
    yield node
    for child in node.get("inner", []):
        yield from walk(child)


def note_files(node, current):
    """Give each location of node its file, which clang prints only where it
    changes, and return the file of the last one."""
    for place in (node.get("loc", {}), *node.get("range", {}).values()):
        for part in (place.get("spellingLoc"), place.get("expansionLoc"), place):
            if part and "offset" in part:
                current = part.setdefault("file", current)
    return current


class Program:
    """A C file and the declarations it makes at file scope."""

    def __init__(self, text, path, tree):
        self.text = text
        self.path = path
        self.references = []  # (name, offset), or (name, None) outside the file
        self.decls = []
        tops = tree.get("inner", [])
        ids = set()
        current = ""
        for top in tops:
            for node in walk(top):
                current = note_files(node, current)
            if top["kind"] in ("FunctionDecl", "VarDecl") and not top.get("isImplicit"):
                ids.add(top["id"])
                self.note_reference(top["name"], top["loc"])
                if expansion(top["loc"]).get("file") == path:
                    self.decls.append(Decl(top, text))
            self.note_uses(top, ids)
        self.refuse_unsupported(tops)

    def note_uses(self, top, ids):
        """The references below top to the declarations in ids."""
        for node in walk(top):
            if node is not top and node.get("storageClass") == "extern":
                raise Skip("a declaration in a function names a global")
            target = node.get("referencedDecl", {})
            if node.get("kind") == "DeclRefExpr" and target.get("id") in ids:
                self.note_reference(target["name"], node["range"]["begin"])

    def refuse_unsupported(self, tops):
        begins = collections.Counter(
            start_of(top) for top in tops
            if expansion(top["range"]["begin"]).get("file") == self.path)
        if any(begins[d.begin] > 1 for d in self.decls):
            raise Skip("one declaration declares several names")
        if not any(d.name == "main" and d.defined for d in self.decls):
            raise Skip("no main")

    def note_reference(self, name, place):
        place = spelling(place)
        self.references.append((name, place["offset"] if place.get("file") == self.path else None))

    def definitions(self):
        return [d for d in self.decls if d.defined]

    def replace(self, edits):
        """The text with each (begin, end, new) applied."""
        out = []
        position = 0
        for begin, end, new in sorted(edits):
            out += [self.text[position:begin], new]
            position = end
        return b"".join(out + [self.text[position:]])


def rewrite_unused(program):
    extra = b"int esbmc_metamorphic_unused(int a)\n{\n  return a + 1;\n}\n"
    return [program.text + b"\n" + extra]


def rewrite_reverse(program):
    defs = program.definitions()
    names = [d.name for d in defs]
    if len(set(names)) != len(names):
        raise Skip("a tentative definition")
    declared = program.replace([(d.begin, d.end, d.declaration) for d in defs])
    ordered = b"\n".join(d.definition for d in reversed(defs))
    return [declared + b"\n" + ordered + b"\n"]


def rewrite_split(program):
    if any(d.static or d.inline for d in program.decls):
        raise Skip("a static or inline name")
    functions = [d for d in program.definitions() if d.is_function]
    moved = [d for d in functions if d.name != "main"]
    if not moved:
        raise Skip("main is the only function")
    stay = [d for d in program.definitions() if d not in moved]
    return [
        program.replace([(d.begin, d.end, d.declaration) for d in moved]),
        program.replace([(d.begin, d.end, d.declaration) for d in stay])
    ]


def rewrite_rename(program):
    names = {d.name for d in program.definitions() if not SPECIAL_NAME.match(d.name)}
    names -= library_names()
    if not names:
        raise Skip("no name to change")
    edits = set()
    for name, offset in program.references:
        if name not in names:
            continue
        if offset is None or program.text[offset:offset + len(name)] != name.encode():
            raise Skip("a reference spelled elsewhere")
        end = offset + len(name)
        edits.add((offset, end, b"esbmc_mm_" + name.encode()))
    return [program.replace(edits)]


REWRITES = {
    "unused": rewrite_unused,
    "reverse": rewrite_reverse,
    "split": rewrite_split,
    "rename": rewrite_rename
}


def check_arguments(variant, args, program):
    """Refuse a rewrite that the test's own options would notice."""
    if variant in ("reverse", "split") and any(a.startswith(ORDER_OPTIONS) for a in args):
        raise Skip("an option names a loop, a claim or a line")
    if variant == "rename":
        words = set(re.findall(r"\w+", " ".join(args[:-1])))
        if words & {d.name for d in program.decls}:
            raise Skip("an option names a function or global")


def clang_arguments(args):
    """The test's own preprocessor options."""
    kept = []
    for option, value in zip(args, args[1:] + [""]):
        if option in ("-I", "-D", "--include-file"):
            kept += ["-include" if option == "--include-file" else option, value]
        elif option.startswith(("-I", "-D")):
            kept.append(option)
    return kept


def parse(clang, args):
    path = args[-1]
    with open(path, "rb") as f:
        text = f.read()
    dump = subprocess.run([clang] + CLANG_FLAGS + clang_arguments(args) +
                          ["-Xclang", "-ast-dump=json", path],
                          stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL,
                          check=False)
    if dump.returncode != 0:
        raise Skip("clang rejects the original")
    return Program(text, path, json.loads(dump.stdout))


def is_valid_c(clang, args, path):
    return subprocess.run([clang] + CLANG_FLAGS + clang_arguments(args) + [path],
                          stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL,
                          check=False).returncode == 0


def run_files(opts, args, texts):
    """ESBMC's verdict on the texts, each a file of one program."""
    work = scratch_dir("metamorphic-")
    args = args[:-1] + ["-I", os.path.dirname(args[-1])]
    try:
        names = []
        for index, text in enumerate(texts):
            names.append(os.path.join(work, f"part{index}.c"))
            with open(names[-1], "wb") as f:
                f.write(text)
        if not all(is_valid_c(opts.clang, args, name) for name in names):
            raise Skip("clang rejects the variant")
        return verdict_of(capture(opts.esbmc, args + names, work, opts.timeout))
    finally:
        drop_scratch(work)


def run_test(case, opts):
    """(test:variant, outcome, detail) for each variant of one test."""
    args = case.generate_run_argument_list(opts.esbmc)[1:]
    try:
        program = parse(opts.clang, args)
        base = run_files(opts, args, [program.text])
    except Skip as why:
        return [(f"{case.name}:{v}", "skipped", str(why)) for v in opts.variants]
    rows = []
    for variant in opts.variants:
        name = f"{case.name}:{variant}"
        try:
            if base in (TIMEOUT, NO_VERDICT):
                raise Skip(f"the original has {base}")
            check_arguments(variant, args, program)
            texts = REWRITES[variant](program)
            verdict = run_files(opts, args, texts)
        except Skip as why:
            rows.append((name, "skipped", str(why)))
            continue
        if verdict == TIMEOUT:
            rows.append((name, "timeout", f"original {base}"))
        else:
            outcome = "agreed" if verdict == base else "diverged"
            rows.append((name, outcome, f"original {base}, variant {verdict}"))
    return rows


def eligible(case):
    """A C test of one file whose verdict is what its test.desc looks at."""
    words = case.test_args.split()
    return (case.test_file.endswith(".c")
            and not any(w.endswith((".c", ".i", ".cpp", ".goto")) for w in words))


def parse_options():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--esbmc", default="build/src/esbmc/esbmc")
    parser.add_argument("--clang", default="clang")
    parser.add_argument("--suite", default="regression/esbmc")
    parser.add_argument("--modes", default="CORE")
    parser.add_argument("--variants", default=",".join(REWRITES))
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--shard", default="0/1", help="run every N-th test, from the I-th")
    parser.add_argument("--baseline")
    opts = parser.parse_args()
    opts.esbmc = esbmc_path(parser, opts.esbmc)
    opts.variants = opts.variants.split(",")
    unknown = set(opts.variants) - set(REWRITES)
    if unknown:
        parser.error(f"unknown variant: {', '.join(sorted(unknown))}")
    return opts


def summarise(rows, variants):
    for variant in variants:
        counts = collections.Counter(o for n, o, _ in rows if n.endswith(":" + variant))
        print(f"{variant:8}" + "".join(f"  {k} {v}" for k, v in sorted(counts.items())))
    reasons = collections.Counter(d for _, o, d in rows if o == "skipped")
    for reason, count in reasons.most_common():
        print(f"SKIPPED {count:5}  {reason}")


def main():
    opts = parse_options()
    index, shards = map(int, opts.shard.split("/"))
    tests = [t for t in collect_tests(opts.suite, opts.modes.split(",")) if eligible(t)]
    tests = tests[index::shards][opts.offset:]
    tests = tests[:opts.limit or None]
    print(f"{len(tests)} tests, variants: {', '.join(opts.variants)}", flush=True)

    rows = []
    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        for result in pool.map(lambda case: run_test(case, opts), tests):
            rows += result
            for name, outcome, detail in result:
                if outcome == "diverged":
                    print(f"DIVERGE {name}: {detail}", flush=True)

    summarise(rows, opts.variants)
    diverged = {n for n, o, _ in rows if o == "diverged"}
    if not any(o == "agreed" for _, o, _ in rows):
        print("no variant was compared")
        return 1
    return 1 if report_baseline(load_baseline(opts.baseline), diverged) else 0


if __name__ == "__main__":
    sys.exit(main())
