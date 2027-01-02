import math
import random

r = random.random()
x = r + math.inf
z = x - x if r < 0.5 else r - 2.0
# z may be a NaN of either sign; anything else is negative.
assert math.isnan(z) or math.copysign(1.0, z) == -1.0
