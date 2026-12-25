assert tuple(x for x in ()) == ()

t = tuple(x for x in [1, 2])
assert t == (1, 2)
assert (1, 2) == t
assert t != (1, 3)
assert t != (1, 2, 3)

assert tuple(s for s in ['a', 'b']) == ('a', 'b')
assert tuple([1, 2]) == (1, 2)

xs = [1, 2]
assert xs != (1, 2)
