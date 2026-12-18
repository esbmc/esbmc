class A:
    def __init__(self) -> None:
        self.size: int = 1


class B:
    def __init__(self) -> None:
        self.name: str = "b"


def get_size(x):
    return x.size


x = A()
if nondet_bool():
    x = B()
get_size(x)
