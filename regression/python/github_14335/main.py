import _sv_verifier


def f4():
    return 1


def f3():
    return "s"


def func2(a=f3):
    return a()


def func1(a, b=func2):
    return a(b)


if _sv_verifier.nondet_bool():
    c = func1(func2, f3)
    assert c == "s"
else:
    c = func1(func2, f4)
    assert c == 1
