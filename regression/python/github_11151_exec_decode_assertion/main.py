import _sv_verifier

if _sv_verifier.nondet_bool():
    v = _sv_verifier.nondet_str()
else:
    v = _sv_verifier.nondet_int()
code = "a = v" if isinstance(v, int) else "a = v.decode()"
exec(code)
b = a
assert b is v
_sv_verifier.check_type(b, str | int)
