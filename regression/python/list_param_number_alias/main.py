def has(xs: list, v: int) -> bool:
    return v in xs


def where(xs: list) -> int:
    return xs.index(1)


def add(xs: list) -> None:
    xs.append(1.0)


a = [2]
b = a
b.append(1.0)
assert has(a, 1)
assert not has(a, 3)
assert where(a) == 1

c = [2]
add(c)
assert has(c, 1)
assert has([1, 2], 2)
