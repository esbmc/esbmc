n = 0


def t() -> int:
    global n
    n += 1
    return n


def add(a: int, b: int) -> int:
    return a + b


x = 1 if 0 <= add(n, t()) <= 9 else 2
assert n == 2
