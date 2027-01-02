def f(t: tuple[int | str, int] | int) -> None:
    pass


f("x")
assert isinstance("x", int)
