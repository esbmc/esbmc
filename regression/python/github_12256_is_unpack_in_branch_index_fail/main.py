from esbmc import nondet_bool, nondet_int

a = [nondet_int(), nondet_int()]
if nondet_bool():
    b, c = a
else:
    c, b = a
assert b is a[1]
