calls = 0


def bump() -> int:
    global calls
    calls = calls + 1
    return 1


def f(*, b: int) -> int:
    return b


assert f(b=len([bump()])) == 1
assert calls == 2
