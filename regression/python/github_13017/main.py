from typing import Callable


def add(a: int, c: int) -> int:
    return a + c


def get() -> Callable[[int, int], int]:
    return add


z = [get()(1, 2) for i in range(2)]
assert z[1] == 3
w = [get()(i, 10) for i in range(3)]
assert w[2] == 12
l: list[int] = []
l.append(get()(4, 5))
assert l[0] == 9
v = get()(2, 2)
assert v == 4
