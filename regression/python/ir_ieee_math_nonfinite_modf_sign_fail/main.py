# The fractional part of -2.0 is -0.0.
import math

x: float = -2.0
frac, whole = math.modf(x)
assert math.copysign(1.0, frac) == 1.0
