import random

# A quarter of the infinity sentinel is a finite real, but inf * 0.25 is inf.
m = random.uniform(1.7976931348623157e308, 1.7976931348623157e308)
inf = m * 10.0
assert inf * 0.25 <= m
