import math

l = [0.0, -0.0]
l.sort(reverse=True)
assert math.copysign(1.0, l[0]) == -1.0
