class A:
    def __init__(self, v):
        self.v = v


def f() -> int:
    xs = [None]
    xs[0] = A(3)
    return xs[0].v


assert f() == 3
