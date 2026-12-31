class P:

    def __init__(self, x: float):
        self.x = x

    def bump(self) -> None:
        self.x += 1.0


class R:

    def __init__(self, y: float):
        self.y = y

    def bump(self) -> None:
        self.y += 10.0


def pick(flag: bool) -> str:
    if flag:
        return "a"
    return "b"


d = {"a": P(1.0), "b": R(2.0)}
v = d[pick(False)]
assert v.y == 2.0
