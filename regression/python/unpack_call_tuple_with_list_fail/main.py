def f():
    return [1], "x"


a, b = f()
assert a[0] == 2
