import random

flag = random.random() < 0.5
if flag:
    r = 12
else:
    r = "ab"
s = str(r)
assert s == "12" or s == "ab"
