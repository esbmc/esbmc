# #10395: len() of str(n) inside a branch; every n here has 3 digits.
import random

n = random.randint(100, 999)
if n > 5:
    s = str(n)
    assert len(s) <= 2
