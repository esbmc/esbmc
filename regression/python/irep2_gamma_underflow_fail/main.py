import math


def check(x: float) -> None:
    assert math.gamma(x) != 0.0


check(-180.5)
