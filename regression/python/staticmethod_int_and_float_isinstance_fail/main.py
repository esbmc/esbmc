class Op:

    @staticmethod
    def f(x):
        return x + 1


assert isinstance(Op.f(2.5), float)
assert isinstance(Op.f(1), float)
