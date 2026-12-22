# math.fabs clears the sign of -0.0.
import math

x: float = -0.0
assert math.copysign(1.0, math.fabs(x)) == -1.0
assert math.fabs(-2.5) == 2.5
