def count(l):
    n = 0
    for c in l:
        for x in c:
            n += 1
    return n


def extend(b, l):
    for c in l:
        t = b + tuple(x for x in c)
        assert len(t) == 1


def prefix(b, l):
    return [b + c for c in l]


assert count([(), ()]) == 0
extend((4,), [(), ()])
assert prefix((4,), [(), ()]) == [(4,), (4,)]
