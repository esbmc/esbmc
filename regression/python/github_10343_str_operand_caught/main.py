import random


def add(x, y):
    return x + y


is_int = random.random() < 0.5
if is_int:
    x, y = 1, "b"
else:
    x, y = "a", "b"
raised = False
try:
    add(x, y)
except TypeError:
    raised = True
assert raised == is_int
