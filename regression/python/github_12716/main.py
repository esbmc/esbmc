# sort(reverse=True) is stable: 0.0 == -0.0, so 0.0 stays first.
import math

l = [0.0, -0.0]
l.sort(reverse=True)
assert math.copysign(1.0, l[0]) == 1.0

m = [1.0, 3.0, 2.0]
m.sort(reverse=True)
assert m[0] == 3.0 and m[1] == 2.0 and m[2] == 1.0

r = True
n = [0.0, -0.0]
n.sort(reverse=r)
assert math.copysign(1.0, n[0]) == 1.0
