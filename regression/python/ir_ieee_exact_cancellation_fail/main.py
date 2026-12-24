import random

a = random.uniform(1.0, 2.0)
b = random.uniform(100.0, 200.0)
d = a - b
assert d + b == a
