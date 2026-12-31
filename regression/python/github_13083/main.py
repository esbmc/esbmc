# #13083: a function bound to the name of a builtin is what a call by that name runs.
from lib import abs_ as abs, min
from other import max

pow = lambda a, b: a - b

assert abs(-3) == 7
assert min(1, 2) == 3
assert max(5, 2) == 3
assert pow(5, 2) == 3
