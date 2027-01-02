import math


def length(x: float, y: float) -> float:
    return math.hypot(x, y)


assert length(3.0, 4.0) < 4.9999
