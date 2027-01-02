class A:
    def __init__(self) -> None:
        self.size: int = 1


class B:
    def __init__(self) -> None:
        self.size: int = 2


def get_size(x):
    return x.size


def main() -> None:
    x = A()
    if nondet_bool():
        x = B()
    n = get_size(x)
    m = x.size
    if isinstance(x, A):
        assert n == 1 and m == 1
    else:
        assert n == 2 and m == 2


main()
