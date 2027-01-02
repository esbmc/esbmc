from functools import reduce

assert reduce(lambda a, b: a + b, [1, 2, 3], 0) == 7
