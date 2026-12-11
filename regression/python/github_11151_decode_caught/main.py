import _sv_verifier

if _sv_verifier.nondet_bool():
    v = _sv_verifier.nondet_str()
else:
    v = _sv_verifier.nondet_int()
a = v
if not isinstance(v, int):
    try:
        a = v.decode()
    except AttributeError:
        a = v
assert a is v
