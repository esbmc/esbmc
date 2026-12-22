import random


def eq(x, y):
    return x == y


def lt(x, y):
    return x < y


is_int = random.random() < 0.5
if is_int:
    x, y = 1, "b"
else:
    x, y = "a", "b"
assert not eq(x, y)
if not is_int:
    assert lt(x, y)
