import random

flag = random.random() < 0.5
if flag:
    r = "a"
else:
    r = 1
r = r.upper()
assert r == "A"
