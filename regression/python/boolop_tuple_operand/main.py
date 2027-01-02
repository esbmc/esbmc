assert (() or 1) == 1
t = ()
assert (t or 2) == 2
assert ((1,) or 2) == (1,)
assert (() and 1) == ()
assert ((1,) and 2) == 2
assert (() or (3,)) == (3,)
assert len((1, 2) or 4) == 2
