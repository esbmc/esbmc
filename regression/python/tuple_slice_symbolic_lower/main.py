def f(shape: tuple, n: int) -> tuple:
    return shape[-n:]


assert f((2, 3, 4), 2) == (3, 4)
assert f((2, 3, 4), 0) == (2, 3, 4)
assert f((2, 3, 4), 5) == (2, 3, 4)
assert len(f((2, 3, 4), 1)) == 1
