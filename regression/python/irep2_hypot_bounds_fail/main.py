import math


def length(x: float, y: float) -> float:
    return math.hypot(x, y)


# The squares overflow, so they must not constrain the result.
assert length(3e200, 4e200) < 4.5e200
