class P:

    def __init__(self, x: float):
        self.x = x


class R:

    def __init__(self, x: float):
        self.z = 0.0
        self.x = x


def read(m: dict, k: str) -> float:
    return m[k].x


one = {"a": R(1.0), "b": R(2.0)}
assert read(one, "b") == 2.0

two = {"a": P(1.0), "b": R(2.0)}
assert len(two) == 2
assert two["b"].x == 2.0
