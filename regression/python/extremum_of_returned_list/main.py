class Counter:

    calls: int = 0


def build(c: Counter) -> list[tuple[int, int]]:
    c.calls = c.calls + 1
    return [(1, 2), (3, 0), (2, 9)]


c = Counter()
best = max(build(c))
assert best == (3, 0)
assert best[0] == 3
assert min(build(c)) == (1, 2)
assert c.calls == 2
