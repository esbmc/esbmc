import math


def to_rad(d):
    return math.radians(d)


def root(x):
    return math.sqrt(x)


assert to_rad(0.5) > 0.0087
assert to_rad(False) == 0.0
assert to_rad(True) > 0.017
assert root(2.25) == 1.5
assert root(True) == 1.0
