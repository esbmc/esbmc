import math


def to_rad(d):
    return math.radians(d)


assert to_rad(0.5) > 0.0087
assert to_rad(False) == 1.0
