def f():
    return [1], "x"


a, b = f()
assert a[0] == 1 and b == "x"
