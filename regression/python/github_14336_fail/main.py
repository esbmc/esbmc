import _sv_verifier


def func1(x="h"):
    return x


def func2(*args):
    return func1(*args)


if _sv_verifier.nondet_bool():
    v = _sv_verifier.nondet_str()
    a = func2(v)
    assert a == v
else:
    v = _sv_verifier.nondet_int()
    a = func2(v)
    assert a == v + 1
