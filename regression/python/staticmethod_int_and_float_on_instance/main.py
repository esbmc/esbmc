class Op:

    @staticmethod
    def f(x):
        return x + 1


o = Op()
assert o.f(1) == 2
assert o.f(2.5) == 3.5
