import random

inc = lambda x: x + 1
if random.random() < 0.5:
    v = random.randint(0, 9)
else:
    v = float(random.randint(0, 9))
a = inc(v)
assert isinstance(a, int)
