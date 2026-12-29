def f(l):
    for c in l:
        t = tuple(x for x in c)
        assert len(t) == 1
        assert t[0] == 4


f([(4,), (4,)])
