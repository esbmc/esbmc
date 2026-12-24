n = 0


def t() -> int:
    global n
    n += 1
    return n


def add(a: int, b: int) -> int:
    return a + b


r = 5 <= add(n, t()) <= add(n, t())
assert n != 1
