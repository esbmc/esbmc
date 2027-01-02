from esbmc import nondet_bool


def func2():
    return 42


if nondet_bool():
    a = "hi"
elif nondet_bool():
    a = "hello"
else:
    a = func2
assert a == "hi"
