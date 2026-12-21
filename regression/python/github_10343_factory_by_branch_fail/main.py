import random


def make(k):
    return lambda x: x + k


use_int = random.random() < 0.5
if use_int:
    r = make(1)(2)
else:
    r = make("a")("b")
if use_int:
    assert r == 3
else:
    assert r != "ba"
