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


d = {"a": P(1.0)}
d["b"] = R(2.0)
d["b"].bump()
assert d["b"].y == 12.0
