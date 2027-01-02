import math


def length(x: float, y: float) -> float:
    return math.hypot(x, y)


# The squares underflow to zero, so they must not constrain the result.
assert length(1.5e-162, 1.5e-162) < 2e-162
