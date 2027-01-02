import random

if random.random() < 0.5:
    v = 2**53 + 1
    big = True
else:
    v = float(random.randint(0, 9))
    big = False
assert not big or v - 1 == 2**53
