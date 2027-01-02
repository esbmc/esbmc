import _sv_verifier

a = [_sv_verifier.nondet_int(), 2]
b = a[0]
a[0] = _sv_verifier.nondet_int()
assert b is a[0]
