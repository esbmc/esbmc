# The target of a walrus is not read, so it is not bound to a temporary (#13025).
k = 0


def reset() -> None:
    global k
    k = 0


def t() -> int:
    return 1


assert (k := sum([t() for i in range(1)])) == 1
assert k == 0
