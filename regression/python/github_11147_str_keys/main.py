import _sv_verifier


def double(x):
    return 2 * x


ops = {"twice": double, "zero": 0}
name = "twice" if _sv_verifier.nondet_bool() else "zero"
op = ops[name]
assert op == 0 or op(4) == 8
