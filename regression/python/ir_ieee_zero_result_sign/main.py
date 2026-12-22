import math
import random

y = -1.0 - random.random()
assert math.copysign(1.0, 0.0 / y) == -1.0
assert math.copysign(1.0, -0.0 / y) == 1.0

x = -3.0 * random.randint(1, 3)
assert math.copysign(1.0, math.fmod(x, 3.0)) == -1.0
