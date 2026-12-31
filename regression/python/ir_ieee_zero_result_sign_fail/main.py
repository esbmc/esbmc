import math
import random

y = -1.0 - random.random()
# 0.0 / y is -0.0.
assert math.copysign(1.0, 0.0 / y) == 1.0
