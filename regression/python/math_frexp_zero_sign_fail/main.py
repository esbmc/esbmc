import math

# frexp keeps the sign of a zero.
assert math.copysign(1.0, math.frexp(-0.0)[0]) == 1.0
