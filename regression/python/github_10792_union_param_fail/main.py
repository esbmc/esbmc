from typing import Union


class A:
    def __init__(self) -> None:
        self.size: int = 1


class B:
    def __init__(self) -> None:
        self.size: int = 2


def get_size(x: Union[A, B]) -> int:
    return x.size


if nondet_bool():
    x = A()
else:
    x = B()
n = get_size(x)
assert n >= 2
