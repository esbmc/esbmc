# #13083: a function bound to the name of a builtin is what a call by that name runs.
from lib import abs_ as abs, min
from other import max

pow = lambda a, b: a - b

# Each holds for the builtin, none for the function that CPython runs.
assert abs(-3) == 3 or min(1, 2) == 1 or max(5, 2) == 5 or pow(5, 2) == 25
