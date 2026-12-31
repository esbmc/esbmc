from typing import Optional


def count(d: dict[str, int] = None) -> int:
    if d is None:
        d = {}
    d["new"] = 1
    return len(d)


def total(d: Optional[dict[str, int]]) -> int:
    result = 0
    if d is not None:
        for key, value in d.items():
            result += value
    return result


def first(d: dict[str, int] | None = None) -> int:
    if not d:
        return 0
    return d["a"]


def same(d: Optional[dict[str, int]]) -> bool:
    return d is not None and d == {"a": 1}


class Store:

    def __init__(self, items: dict[str, int] = None) -> None:
        if items is None:
            items = {}
        self.items = items


assert count() == 1 and count(None) == 1 and count({"a": 1}) == 2
assert total(None) == 0 and total({"a": 1, "b": 2}) == 3
assert first() == 0 and first({}) == 0 and first({"a": 4}) == 4
assert same({"a": 1}) and not same({"a": 2}) and not same(None)

shared = {"a": 1}
count(shared)
assert len(shared) == 2
assert len(Store().items) == 0 and len(Store(shared).items) == 2
