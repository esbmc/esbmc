from typing import Optional


def handler(x):
    pass


class F:

    def __init__(self, v: int):
        self.v = v


def g(f: Optional[F]) -> None:
    handler(f)


g(None)
g(F(1))
