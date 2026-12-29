def make(k):
    return lambda x: x == k


f = make("a")
assert f("a")
assert not f("b")

g = lambda s: s == "hi"
w = "hi"
assert g(w)

p = lambda s, t: s + t
assert p("a", "b") == "ab"

h = lambda s: len(s)
assert h("abc") == 3
