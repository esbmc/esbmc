import random

a = random.uniform(1.0, 2.0)
b = random.uniform(1.0, 2.0)
d = a - b
assert d + b == a
