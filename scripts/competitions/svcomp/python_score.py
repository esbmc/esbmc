#!/usr/bin/env python3
"""Score a benchexec run of the SV-COMP Python category.

BenchExec's own summary adds raw points over all tasks, but the competition
scores the Python category by normalising: within each of Semantics, Type and
SoftwareSystems every task set (a property crossed with a .set file) weighs the
same, and the overall score weighs the three categories the same. A raw total
therefore moves with the size of the largest task set, not with ESBMC.

This reads BenchExec's per-task-set result files, the ones whose `block`
attribute is `Python.<property>.<set>`, and prints a Statistics block with the
normalised scores.

Usage:
    python_score.py results.xml.bz2 [more.xml ...]
"""

import argparse
import collections

from marginal_timeouts import load

CATEGORIES = ("Semantics", "Type", "SoftwareSystems")


def raw_score(expected, status, category):
    """SV-COMP points for one run; only a confirmed verdict scores."""
    if category == "correct":
        return 2 if expected == "true" else 1
    if category == "wrong":
        return -32 if status.startswith("true") else -16
    return 0


def runs(results):
    """Yield (category, task set, expected, status, benchexec category)."""
    for result in results:
        block = (result.get("block") or "").split(".")
        if len(block) != 3 or block[0] != "Python":
            continue
        subset = block[2]
        category = subset if subset in ("Semantics", "Type") else "SoftwareSystems"
        for run in result.iter("run"):
            columns = {c.get("title"): c.get("value") for c in run.findall("column")}
            yield (category, ".".join(block), run.get("expectedVerdict"),
                   columns.get("status", ""), columns.get("category", ""))


def score(results):
    """Normalised scores per category and Overall."""
    points = collections.defaultdict(list)
    for category, task_set, expected, status, outcome in runs(results):
        points[(category, task_set)].append(raw_score(expected, status, outcome))
    scores, cells = {}, {}
    for category in CATEGORIES:
        sets = [p for (c, _), p in points.items() if c == category]
        if not sets:
            continue
        cells[category] = sum(len(p) for p in sets)
        mean = sum(sum(p) / len(p) for p in sets) / len(sets)
        scores[category] = mean * cells[category]
    if cells:
        per_cell = sum(scores[c] / cells[c] for c in cells) / len(cells)
        scores["Overall"] = per_cell * sum(cells.values())
    return scores


def counts(results):
    """Task counts in the shape of BenchExec's Statistics block."""
    tally = collections.Counter()
    for _, _, _, status, outcome in runs(results):
        tally["files"] += 1
        if outcome in ("correct", "wrong"):
            verdict = "true" if status.startswith("true") else "false"
            kind = "correct" if outcome == "correct" else "incorrect"
            tally[kind] += 1
            tally[f"{kind} {verdict}"] += 1
        else:
            tally["unknown"] += 1
    return tally


def report(results):
    tally, scores = counts(results), score(results)
    by_category = ", ".join(f"{c} {scores[c]:.0f}" for c in CATEGORIES if c in scores)
    lines = [
        f"Statistics:          {tally['files']:5} Files",
        f"  correct:           {tally['correct']:5}",
        f"    correct true:    {tally['correct true']:5}",
        f"    correct false:   {tally['correct false']:5}",
        f"  incorrect:         {tally['incorrect']:5}",
        f"    incorrect true:  {tally['incorrect true']:5}",
        f"    incorrect false: {tally['incorrect false']:5}",
        f"  unknown:           {tally['unknown']:5}",
        f"  Score:             {scores.get('Overall', 0):5.0f} ({by_category})",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="+", help="BenchExec result XML files")
    print(report([load(path) for path in parser.parse_args().results]))


if __name__ == "__main__":
    main()
