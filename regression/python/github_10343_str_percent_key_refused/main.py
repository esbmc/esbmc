import random

is_int = random.random() < 0.5
if is_int:
    x = 1
else:
    x = "a"
y = "a" + "%(key)c" % {"key": 0}
assert not (x == y)
