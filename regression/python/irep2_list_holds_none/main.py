def f(x: int | None) -> bool:
    xs = [1, None]
    return x in xs


assert f(None)
assert not f(2)
