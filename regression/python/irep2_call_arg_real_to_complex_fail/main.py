import cmath


def pick(n: int, b: bool, f: float) -> None:
    assert cmath.sqrt(n) == 2
    assert cmath.sqrt(b) == 1
    assert cmath.sqrt(f) == 4


pick(4, True, 9.0)
