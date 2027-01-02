import math

x = 0.5
assert math.ldexp(x, True) == 1.0
assert math.ldexp(x, False) == 0.5
assert math.ldexp(x, 3) == 4.0
