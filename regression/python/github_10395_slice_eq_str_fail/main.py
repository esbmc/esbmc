import random

n = random.randint(0, 9)
s = str(n)
assert s[-1:] == str(n + 1)
