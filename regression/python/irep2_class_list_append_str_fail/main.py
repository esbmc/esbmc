class A:
    xs = [1]


a = A()
a.xs.append("ab")
assert a.xs[1] == "ab"
assert a.xs[1] == "ac"
