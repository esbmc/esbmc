import _sv_verifier

n = _sv_verifier.nondet_int()


def func4():
    return n


def func3():
    return "Hello from func3"


def func2(a=func3):
    return a()


def func1(a, b=func2):
    return a(b)


choice = abs(_sv_verifier.nondet_int()) % 3
if choice == 0:
    c = func1(a=func2, b=func3)
    assert c == "Hello from func3"
elif choice == 1:
    c = func1(a=func2, b=func4)
    assert c == n + 1
else:
    c = func1(a=func2)
    assert c == "Hello from func3"
