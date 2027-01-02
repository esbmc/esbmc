from esbmc import nondet_bool


def func2():
    return 42


if nondet_bool():
    a = "hi"
else:
    a = func2
assert a == "hi"
