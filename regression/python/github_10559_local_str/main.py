def func(n):
    k = "b" + "c"
    return lambda x: x + k


y = func(1)
assert y("a") == "abc"
