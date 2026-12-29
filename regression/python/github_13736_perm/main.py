import math
from math import perm

refused = False
try:
    math.perm(5, -1)
except ValueError:
    refused = True
assert refused
assert math.perm(5) == 120 and perm(4) == 24 and perm(4, None) == 24
assert math.perm(5, 0) == 1 and math.perm(2, 3) == 0
