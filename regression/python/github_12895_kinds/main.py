# A def that is redefined keeps its own recursion, default and value (#12895).
def total(n: int) -> int:
    return 0 if n == 0 else n + total(n - 1)


assert total(3) == 6


def total(n: int) -> int:
    return 0 if n == 0 else 10 * n + total(n - 1)


def use() -> int:
    return total(2)


assert (use(), total(3)) == (30, 60)


def h() -> int:
    return 4


def h(x: int = h()) -> int:
    return x + 1


old = h


def h() -> int:
    return 6


assert (old(), h()) == (5, 6)


def g() -> str:
    return "a"


def g() -> int:
    return 7


assert g() == 7


def abs(v: int) -> int:
    return 8


def abs(v: int) -> int:
    return 9


assert abs(-3) == 9
