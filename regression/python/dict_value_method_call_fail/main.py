class P:

    def __init__(self, x: float):
        self.x = x

    def bump(self) -> None:
        self.x += 1.0


d = {"a": P(1.0)}
d["a"].bump()
assert d["a"].x == 1.0
