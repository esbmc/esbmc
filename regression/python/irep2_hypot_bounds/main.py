import math


def length(x: float, y: float) -> float:
    return math.hypot(x, y)


assert 4.9999 < length(3.0, 4.0) < 5.0001
assert 4.9999 < length(-4.0, 3.0) < 5.0001
assert 1.4142 < length(1.0, 1.0) < 1.4143
assert length(1e-200, 1e-200) >= 1e-200
assert length(1e-200, 1e-200) < 2e-200
assert length(3e200, 4e200) >= 4e200
assert length(3e200, 4e200) < 6e200
