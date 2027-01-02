import math


def length(x: float, y: float) -> float:
    return math.hypot(x, y)


def length3(x: float, y: float, z: float) -> float:
    return math.hypot(x, y, z)


inf = math.inf
nan = math.nan

assert length(-inf, nan) == inf
assert length(nan, -inf) == inf
assert math.isnan(length(nan, 1.0))
assert math.isnan(length(1.0, nan))
assert length(0.0, -3.0) == 3.0
assert length(-3.0, 0.0) == 3.0
assert length(0.0, 0.0) == 0.0

assert length3(nan, 1.0, inf) == inf
assert math.isnan(length3(1.0, nan, 2.0))
assert length3(0.0, -2.0, 0.0) == 2.0
