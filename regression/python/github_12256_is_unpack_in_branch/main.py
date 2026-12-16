from esbmc import nondet_bool, nondet_int

a = [nondet_int(), nondet_int(), nondet_int()]


def first() -> int:
    return a[0]


if nondet_bool():
    b, c, d = a
    assert b is a[0]
    assert c is a[1]
else:
    b, *rest = a
    assert b is a[0]
