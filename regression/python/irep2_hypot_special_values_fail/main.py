import math


def length3(x: float, y: float, z: float) -> float:
    return math.hypot(x, y, z)


assert math.isnan(length3(math.nan, 1.0, math.inf))
