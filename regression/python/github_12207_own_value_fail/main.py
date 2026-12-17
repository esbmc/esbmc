# GitHub #12207: the closure made from 1 adds 1, not the 2 the other one adds.
def func(k):
    return lambda x: x + k


y1 = func(1)
y2 = func(2)
assert y2(5) == 7
assert y1(5) == 7
