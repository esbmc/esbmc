d = {"a": 1}
assert d.get("x", 2.5) == 2.5
assert d.get("a", 2.5) == 1
assert d.get("x", None) is None
assert d.get("x", None) != 0
assert d.pop("x", 2.5) == 2.5
assert d.pop("a", 2.5) == 1


def f(e: dict[str, int]) -> float:
    return e.get("k", 0.5)


assert f({"j": 3}) == 0.5

s = {"a": 1}
assert s.setdefault("b", 2.5) == 2.5
assert s.setdefault("a", 2.5) == 1
