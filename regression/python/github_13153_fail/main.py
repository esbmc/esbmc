class P:

    def __init__(self) -> None:
        self.t = (3, 0)


p = P()


def rebind() -> int:
    p.t = (8, 8)
    return 0


assert False if p.t == (3, rebind()) else True
