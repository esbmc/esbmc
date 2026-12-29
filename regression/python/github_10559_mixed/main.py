def func(k):
    return lambda x: x + k


y = func(2)
a = y(3)
assert type(a) is type(3)
y2 = func("b")
a2 = y2("a")
assert type(a2) is type("a")
