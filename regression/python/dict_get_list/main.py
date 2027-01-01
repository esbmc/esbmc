def first(d: dict[int, list[int]], k: int) -> int:
    y = d.get(k)
    if y is None:
        return -1
    return y[0]


d = {1: [5, 6]}
assert first(d, 1) == 5
assert first(d, 2) == -1

y = d.get(1)
assert y is not None
assert len(y) == 2 and y[1] == 6
y.append(7)
assert d[1] == [5, 6, 7]
