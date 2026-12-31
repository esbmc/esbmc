class A:

    def m(self) -> int:
        return 3


a = A()
del A
assert a.m() == 3

try:
    A()
    caught = False
except NameError:
    caught = True
assert caught


class B:
    pass


def make():
    return B()


b = make()
del B
assert b is not None
