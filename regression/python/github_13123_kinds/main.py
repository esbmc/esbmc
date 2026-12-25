# github.com/esbmc/esbmc/issues/13123: elements of kinds the list model cannot
# compare by value stay apart.
def f(k: int) -> str | None:
    if k == 0:
        return None
    return "q"


def g() -> int:
    return 1


def pick(k):
    if k == 0:
        return 1
    return "a"


assert len({f, g, f}) == 2
assert len({f(0), f(1)}) == 2

b = pick(1)
assert len({2, b}) == 2

assert len({-1, -2, -3, -4, -5, -6, -7, -8, -9}) == 9
