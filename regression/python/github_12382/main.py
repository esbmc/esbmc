class A:

    def f(self) -> int:
        """doc"""
        return 1


class B:

    def f(self) -> int:
        return 2

    def h(self) -> int:
        return 3

    f.__doc__ = A.f.__doc__
    h.__doc__ = "other"


assert B().f() == 2
assert B().h() == 3
