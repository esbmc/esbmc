# len() of a call whose result is an int or a str by path (#12761).
import random


def add(x, y):
    return x + y


if random.random() < 0.5:
    x, y = 1, 2
else:
    x, y = "a", "b"
if x == "a":
    assert len(add(x, y)) == 2
else:
    assert add(x, y) == 3

try:
    n = len(add(x, y))
    raised = False
except TypeError:
    raised = True
assert raised == (x == 1)
