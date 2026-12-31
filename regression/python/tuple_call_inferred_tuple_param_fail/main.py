def f(l):
    for c in l:
        t = tuple(x for x in c)
        assert t[0] == 5


f([(4,), (4,)])
