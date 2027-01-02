import math


def angle(y: float, x: float) -> float:
    return math.atan2(y, x)


assert angle(-0.0, -1.0) == math.pi
