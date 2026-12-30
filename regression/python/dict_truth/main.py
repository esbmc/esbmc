from typing import Optional


def filled(d: Optional[dict[str, int]]) -> int:
    if d:
        return 1
    return 0


def negated(d: Optional[dict[str, int]]) -> int:
    return 0 if not d else 1


def converted(d: Optional[dict[str, int]]) -> bool:
    return bool(d)


def size(d: Optional[dict[str, int]]) -> int:
    chosen = d or {"x": 1, "y": 2}
    return len(chosen)


assert filled(None) == 0 and filled({}) == 0 and filled({"a": 1}) == 1
assert negated({}) == 0 and negated({"a": 1}) == 1
assert not converted({}) and converted({"a": 1})
assert size(None) == 2 and size({}) == 2 and size({"a": 1}) == 1

ages = {"ann": 4}
assert ages and ages["ann"] == 4
same = ages or {"bob": 5}
same["ann"] = 6
assert ages["ann"] == 6

empty = {}
other = empty or {"bob": 5}
assert other["bob"] == 5
