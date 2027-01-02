# A default of the last def calls `f` before that def binds it.
def f(x: int) -> int:
    return x + 1


def h() -> int:
    return f(1)


def f(x: int = h()) -> int:
    return x * 10


assert f() == 20
