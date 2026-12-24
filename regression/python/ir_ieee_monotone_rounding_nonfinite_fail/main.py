import random

m = random.uniform(1.7976931348623157e308, 1.7976931348623157e308)
one = random.uniform(1.0, 1.0)
inf = m * 10.0
assert m + one >= inf
