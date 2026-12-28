calls = 0


def bump() -> int:
    global calls
    calls = calls + 1
    return 1


def f(*, b: int) -> int:
    return b


def g(a: int, *, b: int = 0) -> int:
    return a + b


assert f(b=len([bump()])) == 1
assert calls == 1
assert g(1, b=len([bump(), bump()])) == 3
assert calls == 3
