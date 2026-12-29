import random

# The exact sum is above 1.0, but the double it rounds to is 1.0.
a = random.uniform(1.0, 1.0)
b = random.uniform(1e-17, 1e-17)
assert a + b > 1.0
