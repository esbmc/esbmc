#!/usr/bin/env python3
"""Write a stats-<budget>s file: BenchExec's totals, then a table per category.

The totals keep BenchExec's raw score, which sv_comp_history.py plots. The
table scores as SV-COMP does: a set's score is the sum of its points, a
category's weighs each of its sets the same, and an overall score weighs each
category the same.

This reads the per-task-set result files, the ones whose `block` attribute is
`<language>.<property>.<set>`.

Usage:
    stats_table.py results.xml.bz2 [more.xml ...]
"""

import argparse
import collections

from marginal_timeouts import load
from python_score import raw_score

DEMO = "Demo"
CATEGORIES = {
    "C":
    ("ReachSafety", "MemSafety", "Concurrency", "NoOverflows", "Termination", "SoftwareSystems"),
    "Python": ("Type", "Semantics", "SoftwareSystems"),
}
BY_PROPERTY = {
    "unreach-call": "ReachSafety",
    "valid-memsafety": "MemSafety",
    "valid-memcleanup": "MemSafety",
    "no-overflow": "NoOverflows",
    "termination": "Termination",
}
KINDS = ("Correct true", "Correct false", "Wrong true", "Wrong false", "Unknown", "Timeout",
         "Out of memory", "Error")
HEADER = ("Set", "Tasks", "Safe/Buggy") + KINDS + ("Score", "CPU h")

Run = collections.namedtuple("Run", "language category set expected kind points cputime")


def category_of(block):
    """The category a task set counts in, as in SV-COMP's category-structure.yml."""
    language, prop, name = block.split(".")
    if name == "Huawei-Concurrency-Challenges":
        return DEMO
    family = name.split("-")[0]
    if family in CATEGORIES[language]:
        return family
    return BY_PROPERTY[prop]


def kind_of(status, outcome):
    if outcome in ("correct", "wrong"):
        return f"{outcome.capitalize()} {'true' if status.startswith('true') else 'false'}"
    if outcome == "unknown":
        return "Unknown"
    if status.startswith("TIMEOUT"):
        return "Timeout"
    return "Out of memory" if status.startswith("OUT OF MEMORY") else "Error"


def runs(results):
    found = []
    for result in results:
        block = result.get("block")
        if not block:
            continue
        if result.find("run") is None:
            raise ValueError(f"no runs recorded for {block}")
        language, _, name = block.partition(".")
        for run in result.iter("run"):
            columns = {c.get("title"): c.get("value") for c in run.findall("column")}
            status, outcome = columns.get("status", ""), columns.get("category", "")
            expected = run.get("expectedVerdict")
            found.append(
                Run(language, category_of(block), name, expected, kind_of(status, outcome),
                    raw_score(expected, status, outcome),
                    float(columns.get("cputime", "0s").rstrip("s"))))
    return found


def normalised(parts):
    """(score, tasks) of a category from its parts' (score, tasks), each weighing the same."""
    tasks = sum(n for _, n in parts)
    return sum(score / n for score, n in parts) / len(parts) * tasks, tasks


def score(selected, ignored=None):
    """SV-COMP's score, without the answers of the `ignored` verdict."""
    sets = collections.defaultdict(lambda: collections.defaultdict(list))
    for run in selected:
        counted = ignored is None or not run.kind.endswith(ignored)
        sets[run.category][run.set].append(run.points if counted else 0)
    return normalised([
        normalised([(sum(points), len(points)) for points in members.values()])
        for members in sets.values()
    ])[0]


def row(label, selected, ignored=None):
    kinds = collections.Counter(run.kind for run in selected)
    safe = sum(run.expected == "true" for run in selected)
    return ([label, str(len(selected)), f"{safe}/{len(selected) - safe}"] +
            ["-" if ignored and kind.endswith(ignored) else str(kinds[kind]) for kind in KINDS] +
            [f"{score(selected, ignored):.0f}", f"{sum(r.cputime for r in selected) / 3600:.1f}"])


def category_rows(label, selected):
    yield row(label, selected)
    for name in sorted({run.set for run in selected}):
        yield row(f"  {name}", [run for run in selected if run.set == name])


def table_rows(found):
    yield list(HEADER)
    for language, categories in CATEGORIES.items():
        mine = [r for r in found if r.language == language and r.category != DEMO]
        if not mine:
            continue
        yield []
        yield row(f"{language} Overall", mine)
        if language == "C":
            yield row("C FalseOverall", mine, "true")
            yield row("C TrueOverall", mine, "false")
        for category in categories:
            selected = [run for run in mine if run.category == category]
            if selected:
                yield []
                yield from category_rows(f"{language} {category}", selected)
    demo = [run for run in found if run.category == DEMO]
    if demo:
        yield []
        yield from category_rows("Demo, not in Overall", demo)


def aligned(rows):
    rows = list(rows)
    widths = [max(len(cell) for cell in column) for column in zip(*filter(None, rows))]
    for cells in rows:
        yield "  ".join(
            cell.rjust(width) if i else cell.ljust(width)
            for i, (cell, width) in enumerate(zip(cells, widths)))


def totals(found):
    """The Statistics block BenchExec prints, with its raw score."""
    kinds = collections.Counter(run.kind for run in found)
    right_true, right_false, wrong_true, wrong_false = (kinds[kind] for kind in KINDS[:4])
    right, wrong = right_true + right_false, wrong_true + wrong_false
    best = sum(2 if run.expected == "true" else 1 for run in found)
    return [
        f"Statistics:          {len(found):5} Files",
        f"  correct:           {right:5}",
        f"    correct true:    {right_true:5}",
        f"    correct false:   {right_false:5}",
        f"  incorrect:         {wrong:5}",
        f"    incorrect true:  {wrong_true:5}",
        f"    incorrect false: {wrong_false:5}",
        f"  unknown:           {len(found) - right - wrong:5}",
        f"  Score:             {sum(run.points for run in found):5} (max: {best})",
    ]


def report(results):
    found = runs(results)
    return "\n".join(totals(found) + [""] + list(aligned(table_rows(found))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="+", help="BenchExec result XML files")
    print(report([load(path) for path in parser.parse_args().results]))


if __name__ == "__main__":
    main()
