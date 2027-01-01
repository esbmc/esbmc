class Op:

    @staticmethod
    def f(x):
        return x + 1


assert Op.f(1) == 2
assert Op.f(2.5) == 3.5
