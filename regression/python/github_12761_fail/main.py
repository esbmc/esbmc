# On the int path, len() of 3 raises TypeError (#12761).
import random


def add(x, y):
    return x + y


if random.random() < 0.5:
    x, y = 1, 2
else:
    x, y = "a", "b"
if x == 1:
    n = len(add(x, y))
