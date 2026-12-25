class A:

    def __init__(self) -> None:
        self.v = 4


x = (a := A())
x.v = 5
assert a.v == 5


def f() -> int:
    y = (b := A())
    b.v = 7
    return y.v


assert f() == 7
