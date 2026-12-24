n = 0


def pair() -> tuple[int, int]:
    global n
    n = n + 1
    return 1, 2


a = 1
assert (a, 2) == pair()
assert n == 2
