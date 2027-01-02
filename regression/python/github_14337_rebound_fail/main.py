def func(k):
    return lambda x: x + k


k = 1
y = func(k)
k = 5
a = y(2)
assert a == 3
assert y(4) == 9
