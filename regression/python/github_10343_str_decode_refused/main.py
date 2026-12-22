import random

is_int = random.random() < 0.5
if is_int:
    x = 1
else:
    x = "a"
y = "a" + bytes([0]).decode()
assert not (x == y)
