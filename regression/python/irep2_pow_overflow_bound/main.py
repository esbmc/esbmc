import math


def power(x: float, y: float) -> float:
    return math.pow(x, y)


assert power(3.9, 500.0) > 0.9
assert power(0.3, -340.0) > 0.9
