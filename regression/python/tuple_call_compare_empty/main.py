def f(t: list) -> tuple:
    return tuple(t)


assert f([]) == ()
assert f([1]) != ()
