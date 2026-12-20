import _sv_verifier


def add(a, b):
    return a + b


if _sv_verifier.nondet_bool():
    r1 = add(1, 2)
else:
    r1 = add("x", "y")
assert r1 == 3 or r1 == "xy"
