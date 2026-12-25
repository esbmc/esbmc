# Keywords are evaluated in source order, not parameter order (#12759).
n = 1


def bump() -> int:
    global n
    n = n + 1
    return n


def f(a: int, b: int, c: int = 5, d: int = 7) -> int:
    return a * 1000 + b * 100 + c * 10 + d


assert f(b=bump(), a=bump()) == 3257
assert f(b=n, a=bump(), d=n) == 4354
assert f(1, d=bump(), c=n, b=bump()) == 1655
