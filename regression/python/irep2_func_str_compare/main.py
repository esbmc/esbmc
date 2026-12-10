def f():
    return 1


s = "s"
assert f is not s
assert not (f is s)
