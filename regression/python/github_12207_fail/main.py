def func(k):
    return lambda x: x + k


x = 5
y1 = func(1)
a = y1(x)
assert a == 6
y2 = func(2)
b = y2(x)
assert b == 8
