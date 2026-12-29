class P:

    def __init__(self, x: float):
        self.x = x


class R:

    def __init__(self, x: float):
        self.z = 0.0
        self.x = x


def read(m: dict, k: str) -> float:
    return m[k].x


d = {"a": P(1.0), "b": R(2.0)}
assert read(d, "b") == 2.0
