# A keyword-only argument is read before a later argument's call (#13024).
n = 0


def bump() -> int:
    global n
    n += 1
    return n


def f(*, a: int, b: int) -> int:
    return a * 10 + b


assert f(a=n, b=bump()) == 11
