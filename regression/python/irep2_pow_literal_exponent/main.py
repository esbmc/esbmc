import math


def near(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-12 * b


def check(x: float) -> None:
    assert math.pow(x, 1.0) == x
    assert near(math.pow(x, 0.5), 1.5)
    assert math.pow(x, 4.0) == 25.62890625
    assert near(math.pow(x, -2.0), 1.0 / 5.0625)
    assert math.pow(x, 9.0) > 2.2


def inexact(x: float) -> None:
    assert near(math.pow(x, 3.0), 0.001)


check(2.25)
inexact(0.1)
