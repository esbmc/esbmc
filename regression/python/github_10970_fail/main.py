# xs[0] is 1, so the assertion fails as in CPython (#10970).
def first(xs: list[int]) -> int:
    return xs[0]


xs = [1, 1.0]
assert first(xs) != 1
