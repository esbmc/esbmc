class A:
    def f(self):
        return 1


class B:
    def g(self):
        return 2


def f(x):
    if isinstance(x, A):
        res = x.f()
    elif isinstance(x, B):
        res = x.g()
    else:
        res = None
    return res


a = f(A())
assert isinstance(a, int)
assert a == 1
