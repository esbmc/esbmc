class A:

    def f(self) -> int:
        """doc"""
        return 1


class B:

    def f(self) -> int:
        return 2

    f.__doc__ = A.f.__doc__


assert B().f() == 1
