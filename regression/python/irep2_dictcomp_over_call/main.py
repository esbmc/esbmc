def f() -> list[int]:
    return [1, 2]


d = {x: x + 1 for x in f()}
assert len(d) == 2
