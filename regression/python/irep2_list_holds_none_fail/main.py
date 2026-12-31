def f(x: int | None) -> bool:
    xs = [1, None]
    return x in xs


assert not f(None)
