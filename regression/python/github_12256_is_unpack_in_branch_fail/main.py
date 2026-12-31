from esbmc import nondet_bool, nondet_int

a = [nondet_int(), nondet_int()]
if nondet_bool():
    b, c = a
else:
    b = nondet_int()
assert b is a[0]
