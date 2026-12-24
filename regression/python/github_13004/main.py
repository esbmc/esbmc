n = 0


def idx() -> int:
    global n
    n += 1
    return 0


def neg() -> int:
    global n
    n += 1
    return -1


ls = [7, 8]
x = ls[idx()]
assert n == 1
assert x == 7
y = ls[neg()]
assert n == 2
assert y == 8


def g(m: list[int]) -> int:
    return m[idx()]


assert g([5]) == 5
assert n == 3
