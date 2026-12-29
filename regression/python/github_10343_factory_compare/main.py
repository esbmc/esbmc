import random


def make(k):
    return lambda x: x == k


is_int = random.random() < 0.5
if is_int:
    k, x = 1, 1
else:
    k, x = "a", "b"
assert make(k)(x) == is_int
