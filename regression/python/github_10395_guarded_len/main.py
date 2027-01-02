# #10395: len() of str(n) inside a branch scanned without a concrete bound.
import random

n = random.randint(-5, 2000)
if 0 <= n < 1000:
    s = str(n)
    assert 1 <= len(s) <= 3
