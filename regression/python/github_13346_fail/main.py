n = 0


def t() -> int:
    global n
    n = 2
    return n


class C:

    def __init__(self, *, a: int) -> None:
        self.v = a


assert C(a=t()).v == 3
