# https://github.com/esbmc/esbmc/issues/12256
import _sv_verifier

a = [_sv_verifier.nondet_int(), _sv_verifier.nondet_int()]
if _sv_verifier.nondet_bool():
    b, c = a
    assert b is a[0]
    assert c is a[1]
