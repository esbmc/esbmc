from esbmc import nondet_bool, nondet_int

a = [nondet_int(), nondet_int(), nondet_int()]
if nondet_bool():
    *rest, b = a
    assert b is a[1]
