import math

l = [1.0, 4.0]
assert math.fabs(max(l)) == 4.0
assert math.fabs(min(l)) == 1.0
assert math.fabs(sum(l)) == 5.0
assert math.sqrt(max(l)) == 2.0
assert math.copysign(max(l), -1.0) == -4.0
