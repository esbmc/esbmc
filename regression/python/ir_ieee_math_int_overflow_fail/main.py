import math

a = 2**400
big = a * a * a
assert not math.isnan(big)
