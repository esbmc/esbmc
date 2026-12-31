import _sv_verifier


def func(k):
    return lambda x: x + k


if _sv_verifier.nondet_bool():
    k = _sv_verifier.nondet_int() % 1000
    x = _sv_verifier.nondet_int() % 1000
else:
    k = _sv_verifier.nondet_str()
    x = _sv_verifier.nondet_str()
y = func(k)
a = y(x)
assert type(a) is not type(x)
assert a == x + k
