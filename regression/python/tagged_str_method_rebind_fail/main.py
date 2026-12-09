import random

flag = random.random() < 0.5
if flag:
    r = "a"
else:
    r = 1
if flag:
    r = r.upper()
    assert r == "a"
else:
    assert r == 1
