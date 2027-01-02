import math
import numpy as np


def power(x: float, y: float) -> float:
    return math.pow(x, y)


def sign(x: float) -> float:
    return math.copysign(1.0, x)


inf = math.inf

assert power(-1.0, inf) == 1.0
assert power(0.5, inf) == 0.0
assert power(0.5, -inf) == inf
assert power(2.0, inf) == inf
assert power(2.0, -inf) == 0.0

assert power(inf, 2.0) == inf
assert power(inf, -2.0) == 0.0
assert power(-inf, 3.0) == -inf
assert power(-inf, 2.0) == inf
assert power(-inf, 0.5) == inf
assert sign(power(-inf, -3.0)) == -1.0
assert sign(power(-inf, -2.0)) == 1.0

assert sign(power(-0.0, 3.0)) == -1.0
assert sign(power(-0.0, 2.0)) == 1.0


def numpy_power(x: float, y: float) -> float:
    return np.power(x, y)


assert numpy_power(-0.0, -3.0) == -inf
assert numpy_power(0.0, -3.0) == inf
assert numpy_power(-0.0, -2.0) == inf
assert math.isnan(numpy_power(-2.0, 0.5))

assert math.isnan(power(math.nan, 2.0))
assert math.isnan(power(2.0, math.nan))
assert power(math.nan, 0.0) == 1.0
assert power(1.0, math.nan) == 1.0

assert power(-2.0, 3.0) < -1.9
assert power(-2.0, 2.0) > 1.9
assert 0.9 < power(4.0, 0.5) < 4.1
assert 0.2 < power(0.25, 0.5) < 1.1

caught = 0
try:
    power(-2.0, 0.5)
except ValueError:
    caught += 1
try:
    power(0.0, -1.0)
except ValueError:
    caught += 1
try:
    power(10.0, 400.0)
except OverflowError:
    caught += 1
try:
    power(0.1, -400.0)
except OverflowError:
    caught += 1
assert caught == 4
