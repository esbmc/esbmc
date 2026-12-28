def extend(b, l):
    for c in l:
        t = b + tuple(x for x in c)
        assert len(t) == 0


extend((4,), [(), ()])
