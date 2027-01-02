import _sv_verifier


def add(a, b):
    return a + b


x = _sv_verifier.nondet_int()
s = _sv_verifier.nondet_str()
if _sv_verifier.nondet_bool():
    r1 = add(x, 2)
else:
    r1 = add(s, "y")
assert r1 == x + 2
