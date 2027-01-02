import math
import random

x = random.random() + math.inf
n = x - x
# Negation flips the sign of a NaN, so the two never agree.
assert math.copysign(1.0, n) == math.copysign(1.0, -n)
