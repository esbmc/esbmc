import math
import numpy as np


def log(x: float) -> float:
    return math.log(x)


def sin(x: float) -> float:
    return math.sin(x)


def cosh(x: float) -> float:
    return math.cosh(x)


def gamma(x: float) -> float:
    return math.gamma(x)


def np_log(x: float) -> float:
    return np.log(x)


def np_arctan(x: float) -> float:
    return np.arctan(x)


def np_arcsin(x: float) -> float:
    return np.arcsin(x)


def np_cos(x: float) -> float:
    return np.cos(x)


inf = math.inf

caught = 0
try:
    log(0.0)
except ValueError:
    caught += 1
try:
    log(-1.0)
except ValueError:
    caught += 1
try:
    sin(-inf)
except ValueError:
    caught += 1
try:
    cosh(1000.0)
except OverflowError:
    caught += 1
try:
    gamma(-1e-309)
except OverflowError:
    caught += 1
assert caught == 5

assert log(inf) == inf
assert cosh(-inf) == inf
assert math.isnan(log(math.nan))
assert log(1.0) == 0.0
assert log(2.0) == 0.6931471805599453
assert cosh(0.0) == 1.0
assert gamma(-0.25) < 0.0

assert np_log(0.0) == -inf
assert np.isnan(np_log(-1.0))
assert np.isnan(np_cos(inf))
assert 1.57 < np_arctan(inf) < 1.58
assert -1.58 < np_arctan(-inf) < -1.57
assert math.copysign(1.0, np_arcsin(-0.0)) == -1.0
assert np.isnan(np_arcsin(1.5))
assert 1.57 < np_arcsin(1.0) < 1.58

assert 0.84 < np.sin(1.0) < 0.85
assert 2.23 < np.hypot(1.0, 2.0) < 2.24
