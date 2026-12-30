def f(shape: tuple, n: int) -> tuple:
    return shape[-n:]


assert f((2, 3, 4), 2) == (2, 3)
