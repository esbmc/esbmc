import random


def same(p, q):
    return p == q


is_int = random.random() < 0.5
x = 1 if is_int else "a"
y = "%d%% cut" % 5
assert not same(x, y)
assert not same(x, "5%")
