def f(xs: list[int] | None) -> bool:
    return 1 in xs


assert f([1, 2])
try:
    f(None)
    assert False
except TypeError:
    pass
