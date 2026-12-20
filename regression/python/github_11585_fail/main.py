import _sv_verifier

a = [_sv_verifier.nondet_int(), 2]
b = a[0]
assert b is not a[0]
