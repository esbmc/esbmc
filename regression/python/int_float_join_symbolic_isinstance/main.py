import random

inc = lambda x: x + 1
if random.random() < 0.5:
    v = random.randint(0, 9)
    is_int = True
else:
    v = float(random.randint(0, 9))
    is_int = False
a = inc(v)
assert isinstance(a, int) if is_int else isinstance(a, float)
