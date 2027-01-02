def func(k):
    return lambda x: x + k


y2 = func("b")
a2 = y2("a")
assert type(a2) is type("a")
assert a2 == "ab"
