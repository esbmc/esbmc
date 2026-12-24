import random

# max + 1.0 rounds to max, although its exact value is the infinity sentinel.
m = random.uniform(1.7976931348623157e308, 1.7976931348623157e308)
one = random.uniform(1.0, 1.0)
inf = m * 10.0
nan = inf - inf
assert m + one < inf
assert not (one + one > nan)
assert inf - one >= m
