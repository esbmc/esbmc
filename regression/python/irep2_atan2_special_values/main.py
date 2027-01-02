import math


def angle(y: float, x: float) -> float:
    return math.atan2(y, x)


def sign(x: float) -> float:
    return math.copysign(1.0, x)


inf = math.inf
pi = math.pi

assert angle(inf, inf) == pi / 4
assert angle(-inf, inf) == -pi / 4
assert angle(inf, -inf) == 3 * pi / 4
assert angle(-inf, 1.0) == -pi / 2
assert angle(inf, -1.0) == pi / 2

assert angle(-1.0, inf) == 0.0
assert sign(angle(-1.0, inf)) == -1.0
assert sign(angle(1.0, inf)) == 1.0
assert angle(1.0, -inf) == pi
assert angle(-1.0, -inf) == -pi

assert sign(angle(-0.0, 0.0)) == -1.0
assert angle(-0.0, 0.0) == 0.0
assert angle(0.0, -0.0) == pi
assert angle(-0.0, -1.0) == -pi
assert angle(0.0, 1.0) == 0.0

assert angle(1.0, 0.0) == pi / 2
assert angle(-1.0, -0.0) == -pi / 2

assert math.isnan(angle(math.nan, 1.0))
assert math.isnan(angle(0.0, math.nan))

assert 0.78 < angle(1.0, 1.0) < 0.79
assert -2.36 < angle(-1.0, -1.0) < -2.35
assert 0.46 < angle(1.0, 2.0) < 0.47
