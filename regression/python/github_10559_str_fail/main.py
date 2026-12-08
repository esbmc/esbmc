def func(k):
    return lambda x: x + k


y2 = func("b")
a2 = y2("a")
assert a2 == "ba"
