import math
import numpy as np


def np_sqrt(x: float) -> float:
    return np.sqrt(x)


assert math.atan2(1.0, 1.0) == math.pi / 4
assert 25.0 < np.power(3.7, 2.5) < 27.0
assert 3.35 < math.hypot(1.0, 2.0, 2.5) < 3.36
assert np.arctan2(0.0, -1.0) == math.pi
assert np_sqrt(4.0) == 2.0

caught = 0
try:
    math.pow(0.0, -1.0)
except ValueError:
    caught += 1
assert caught == 1
