import _sv_verifier


def f():
    return 1


d = {1: f, 2: 3}
v = d[2 if _sv_verifier.nondet_bool() else 5]
assert v == 3 or v() == 1
