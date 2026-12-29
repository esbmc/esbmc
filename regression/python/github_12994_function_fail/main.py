# Functions that call each other read an argument before a later call (#12994).
n = 1


def t() -> int:
    global n
    n += 1
    return n


def even(k: int, a: int, b: int) -> int:
    if k == 0:
        return a * 10 + b
    return odd(k - 1, n, t() + 0)


def odd(k: int, a: int, b: int) -> int:
    if k == 0:
        return a * 10 + b
    return even(k - 1, n, t() + 0)


assert even(1, 0, 0) != 12
