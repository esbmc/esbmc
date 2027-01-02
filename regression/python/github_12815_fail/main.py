def make(k):
    return lambda x: x == k


f = make("a")
assert f("b")
