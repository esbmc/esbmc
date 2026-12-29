import _sv_verifier


def double(x):
    return 2 * x


if _sv_verifier.nondet_bool():
    op = double
    assert op(4) == 9
else:
    op = 0
    assert op == 0
