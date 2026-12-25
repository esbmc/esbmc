# Issue 10343: a loop variable over a list of strs and numbers passed to a function
def ident(x):
    return x


seen = 0
for t in [1, "a", 2]:
    r = ident(t)
    assert r == t
    seen = seen + 1
assert seen == 2
