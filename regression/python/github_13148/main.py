n = 0


def pair() -> tuple[int, int]:
    global n
    n = n + 1
    return 1, 2


a = 1
assert (a, 2) == pair()
assert n == 1
assert pair() != (a, 3)
assert n == 2
assert (a, 1) < pair()
assert n == 3
assert not (pair() == (a, 2, 3))
assert n == 4
