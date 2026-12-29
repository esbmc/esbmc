import random

a = random.uniform(0.0, 1.0)
b = random.uniform(0.0, 1.0)
c = random.uniform(1.0, 9.0)
assert a + b <= 2.0
assert a * b <= a
assert a / c <= 1.0
s = a + b
assert s <= 2.0
