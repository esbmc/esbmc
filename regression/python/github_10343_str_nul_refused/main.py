import random


def eq(x, y):
    return x == y


is_int = random.random() < 0.5
if is_int:
    x, y = 1, "a\0"
else:
    x, y = "a", "a\0"
assert not eq(x, y)
