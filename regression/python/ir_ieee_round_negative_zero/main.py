import math

a = round(-0.4, 0)
b = round(-0.004, 2)
c = round(-0.0, 1)
assert math.copysign(1.0, a) == -1.0
assert math.copysign(1.0, b) == -1.0
assert math.copysign(1.0, c) == -1.0
assert math.copysign(1.0, round(0.4, 0)) == 1.0
assert a == 0.0
