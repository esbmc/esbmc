# An argument is read before a comprehension in a later argument runs (#13025).
n = 0


def t() -> int:
    global n
    n += 1
    return n


def f(a: int, b: int) -> int:
    return a * 10 + b


assert f(n, len([t() for i in range(1)])) == 11
