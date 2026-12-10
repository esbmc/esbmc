import random

y = "a"
if random.random() < 0.5:
    x = 1
else:
    x = "s"
if random.random() < 0.5:
    y = x + x
assert x == 1 or x == "s"
