xs = [1, 2]
t = tuple(xs)
assert t != [1, 2]
assert not (t == [1, 2])
assert [1, 2] != t
assert t == (1, 2)
assert t != (1, 3)
assert t == tuple([1, 2])
assert list(t) == [1, 2]
assert [t, 3] != [[1, 2], 3]
assert [t] == [tuple(xs)]


def same(a: list, b: list) -> bool:
    return a == b


assert not same(t, [1, 2])
assert same(t, tuple(xs))
assert same(xs, [1, 2])
