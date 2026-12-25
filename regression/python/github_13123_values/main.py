# github.com/esbmc/esbmc/issues/13123: equal numbers of different types are
# one element, and two instances of a class without __eq__ are two.
class C:

    def __init__(self, v: int) -> None:
        self.v = v


a = C(1)
b = a
assert len({a, b, C(1)}) == 2
assert len({C(1), C(1)}) == 2

assert len({1, 2, 2}) == 2
assert len({1, True, 1.0}) == 1

s = "ab"
assert len({s, "ab", "cd"}) == 2
assert len({(1, 2), (len(s), 1), (1, len(s))}) == 2
