def count(word: str) -> int:
    seen = {}
    for c in word:
        seen.setdefault(c, 0)
        seen[c] += 1
    return seen["a"]


def updated():
    d = {}
    if True:
        d.update({"a": 1, "b": 2})
    return d["a"] + d["b"]


def by_keyword():
    d = {}
    d.update(a=3)
    return d["a"]


def pack(**kwargs):
    kwargs.setdefault("a", 4)
    return kwargs["a"]


assert count("aba") == 2
assert updated() == 3
assert by_keyword() == 3
assert pack() == 4
d = {}
d.setdefault("a", 5)
x = d["a"]
assert x == 5
