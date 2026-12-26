t = tuple()
assert t == ()
assert len(t) == 0
assert tuple() != (1,)
assert t + (1,) == (1,)
u: tuple = tuple()
assert len(u) == 0
for x in tuple():
    assert False
