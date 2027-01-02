import _sv_verifier


def func(k):
    return lambda x: x + k


if _sv_verifier.nondet_bool():
    k = 1
    x = 2
else:
    k = "a"
    x = "b"
y = func(k)
a = y(x)
assert a == x + k
